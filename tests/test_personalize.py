"""neuralsurgeon.personalize: registry immutability, eligibility, promotion gate, exact rollback.

The CodeProof round trip runs only when a codeproof binary is available
(CODEPROOF_BIN or PATH); everything else needs nothing but the standard library.
"""

from __future__ import annotations

import json
import os
import shutil
import time

import pytest

from neuralsurgeon.personalize import (
    Approval,
    BaseIdentity,
    Candidate,
    Deployments,
    InterventionSpec,
    Registry,
    Requirements,
    plan,
)
from neuralsurgeon.personalize import codeproof as cp
from neuralsurgeon.personalize.computemesh import Job
from neuralsurgeon.personalize.registry import sha256_file, strict_load

BASE = BaseIdentity("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775", "sha256:" + "ab" * 32)


def _reg(tmp_path):
    reg = Registry(tmp_path / "reg")
    reg.add_base(BASE)
    return reg


def _spec(reg, tmp_path, name="retrieval-facts", kind="retrieval", payload=b"store v1", producer="ns-campaign3"):
    f = tmp_path / f"{name}.bin"
    f.write_bytes(payload)
    d = reg.add_artifact(f)
    s = InterventionSpec(
        name=name,
        kind=kind,
        base_id=BASE.id,
        base_weights_digest=BASE.weights_digest,
        artifacts={"store": d},
        producer=producer,
        data_classes=("business_facts",),
        reversible="detach" if kind != "weight_delta" else "rebuild",
    )
    reg.add(s)
    return s


def _decision(digest, outcome="accept", age_s=0.0):
    from datetime import datetime, timezone

    t = datetime.fromtimestamp(time.time() - age_s, tz=timezone.utc).isoformat().replace("+00:00", "Z")
    return {
        "outcome": outcome,
        "subjects": [{"kind": "model", "name": "x", "digest": digest}],
        "decided_at": t,
        "decision_digest": "sha256:" + "cd" * 32,
    }


def _cand(spec, reg, **kw):
    md = sha256_file(reg.manifest_path(spec.id))
    base = dict(
        spec_id=spec.id,
        kind=spec.kind,
        manifest_digest=md,
        decision=_decision(md),
        decision_verified=True,
        accepted_rate=0.9,
        n=60,
        cost={"prep_s": 10.0, "search_s": 0.0, "eval_s": 60.0, "per_query_s": 1.0},
        collateral={"neighbour_changed": 0.0},
        latency_p95_s=1.5,
        data_classes=spec.data_classes,
        reversible=spec.reversible,
    )
    return Candidate(**(base | kw))


def test_records_are_immutable_and_bound_to_base(tmp_path):
    reg = _reg(tmp_path)
    s = _spec(reg, tmp_path)
    assert reg.get(s.id) == s
    assert s.id in reg.list()
    other = InterventionSpec(name="x", kind="prompt", base_id=BASE.id, base_weights_digest="sha256:" + "00" * 32)
    with pytest.raises(ValueError, match="different base"):
        reg.add(other)
    with pytest.raises(FileExistsError):
        reg._write_once(reg.manifest_path(s.id), b"{}")
    with pytest.raises(ValueError):
        InterventionSpec(name="x", kind="magic", base_id=BASE.id, base_weights_digest=BASE.weights_digest)


def test_strict_json_rejects_nan_and_duplicate_keys():
    with pytest.raises(ValueError):
        strict_load('{"a": NaN}')
    with pytest.raises(ValueError):
        strict_load('{"a": 1, "a": 2}')


def test_planner_picks_cheapest_eligible_and_explains_the_rest(tmp_path):
    reg = _reg(tmp_path)
    cheap = _spec(reg, tmp_path, "prompt", "prompt", b"p")
    dear = _spec(reg, tmp_path, "lora", "adapter", b"a")
    stale = _spec(reg, tmp_path, "stale", "steering", b"s")
    unbound = _spec(reg, tmp_path, "unbound", "steering", b"u")
    unmeasured = _spec(reg, tmp_path, "unmeasured", "steering", b"m")
    leaky = _spec(reg, tmp_path, "edit", "weight_delta", b"w")
    inconclusive = _spec(reg, tmp_path, "inc", "steering", b"i")
    cands = [
        _cand(cheap, reg, cost={"prep_s": 0.0, "search_s": 30.0, "eval_s": 60.0, "per_query_s": 1.2}),
        _cand(dear, reg, cost={"prep_s": 900.0, "search_s": 0.0, "eval_s": 60.0, "per_query_s": 1.0}),
        _cand(stale, reg, decision=_decision(sha256_file(reg.manifest_path(stale.id)), age_s=90 * 86400)),
        _cand(unbound, reg, decision=_decision("sha256:" + "ee" * 32)),
        _cand(unmeasured, reg, accepted_rate=None),
        _cand(leaky, reg, collateral={"neighbour_changed": 0.4}),
        _cand(inconclusive, reg, decision=_decision(sha256_file(reg.manifest_path(inconclusive.id)), "block")),
    ]
    p = plan(cands, Requirements(min_accepted=0.8, max_collateral={"neighbour_changed": 0.1}, volume=10_000))
    assert p.recommended == dear.id  # 960 + 10000*1.0 < 90 + 10000*1.2 CPU-s at equal quality
    p2 = plan(cands, Requirements(min_accepted=0.8, max_collateral={"neighbour_changed": 0.1}, volume=100))
    assert p2.recommended == cheap.id  # at low volume the prompt wins (crossover near 4,700 queries)
    why = {r["spec_id"].split("@")[0]: " ".join(r["reasons"]) for r in p.ineligible}
    assert "stale" in why["stale"]
    assert "not bound" in why["unbound"]
    assert "not measured" in why["unmeasured"]
    assert "neighbour_changed" in why["edit"]
    assert "block" in why["inc"]


def test_facts_that_change_often_stay_out_of_weights(tmp_path):
    reg = _reg(tmp_path)
    w = _spec(reg, tmp_path, "edit", "weight_delta", b"w")
    p = plan([_cand(w, reg)], Requirements(min_accepted=0.8, facts_change_often=True))
    assert p.recommended is None
    assert "retrieval" in p.ineligible[0]["reasons"][0]


def test_promotion_needs_accept_binding_and_independent_approval_and_rollback_is_exact(tmp_path):
    reg = _reg(tmp_path)
    dep = Deployments(reg)
    a = _spec(reg, tmp_path, "v1", "retrieval", b"store v1")
    b = _spec(reg, tmp_path, "v2", "retrieval", b"store v2")
    da, db = (sha256_file(reg.manifest_path(s.id)) for s in (a, b))
    dec_a, dec_b = _decision(da), _decision(db)
    ok_a = Approval("owner@example", da, dec_a["decision_digest"], "meets bar")
    dep.promote("support-facts", a.id, dec_a, ok_a)
    with pytest.raises(PermissionError, match="not accept"):
        dep.promote(
            "support-facts", b.id, _decision(db, "escalate"), Approval("owner", db, dec_b["decision_digest"], "")
        )
    with pytest.raises(PermissionError, match=r"not .*about this candidate"):
        dep.promote("support-facts", b.id, dec_a, Approval("owner", db, dec_a["decision_digest"], ""))
    with pytest.raises(PermissionError, match="producer"):
        dep.promote("support-facts", b.id, dec_b, Approval("ns-campaign3", db, dec_b["decision_digest"], ""))
    with pytest.raises(PermissionError, match="approval does not name"):
        dep.promote("support-facts", b.id, dec_b, Approval("owner", da, dec_b["decision_digest"], ""))
    dep.promote("support-facts", b.id, dec_b, Approval("owner", db, dec_b["decision_digest"], "v2"))
    assert dep.current("support-facts") == b.id
    dep.rollback("support-facts", "owner", "regression")
    assert dep.current("support-facts") == a.id
    # an altered artifact makes rollback to it refuse
    dep.promote("support-facts", b.id, dec_b, Approval("owner", db, dec_b["decision_digest"], "v2 again"))
    art = reg.root / "artifacts" / a.artifacts["store"].replace(":", "_")
    art.write_bytes(b"tampered")
    with pytest.raises(FileNotFoundError, match="altered"):
        dep.rollback("support-facts", "owner", "regression")


def test_cmesh_job_is_idempotent_and_keeps_secrets_off_the_command_line(monkeypatch):
    monkeypatch.setenv("CMESH_BIN", "/bin/true")
    j = Job(name="steer-calib", command=["python", "arm.py", "{i}"], tasks=12, mem_mib=4096)
    argv = j.argv()
    assert argv[argv.index("--range") + 1] == "0:11"
    assert j.request_id() == Job(name="steer-calib", command=["python", "arm.py", "{i}"], tasks=12).request_id()
    assert not any("TOKEN" in x for x in argv)
    with pytest.raises(ValueError, match="secrets"):
        Job(name="x", command=["true"], env={"HF_TOKEN": "x"}).argv()


codeproof_bin = os.environ.get("CODEPROOF_BIN") or shutil.which("codeproof")


@pytest.mark.skipif(not codeproof_bin, reason="codeproof binary not available")
def test_codeproof_round_trip_gates_on_the_lower_bound(tmp_path):
    reg = _reg(tmp_path)
    s = _spec(reg, tmp_path)
    manifest = reg.manifest_path(s.id)
    ds = cp.write_jsonl(tmp_path / "ds.jsonl", [{"id": str(i), "input": i, "expected": "accepted"} for i in range(60)])
    policy = cp.forma_policy(tmp_path / "policy.toml", min_score=0.8, min_n=30)
    results = {}
    for name, k in (("good", 59), ("borderline", 50)):
        pr = cp.write_jsonl(
            tmp_path / f"{name}.jsonl",
            [{"id": str(i), "output": "accepted" if i < k else "rejected"} for i in range(60)],
        )
        rep = tmp_path / f"{name}.report.json"
        cp.eval_model(
            dataset=ds,
            predictions=pr,
            model=s.name,
            manifest=manifest,
            task="facts",
            out=rep,
            min_score=0.8,
            min_samples=30,
        )
        cp.seal(rep)
        dec_path = tmp_path / f"{name}.decision.json"
        results[name] = (cp.gate(policy=policy, reports=[rep], decision_out=dec_path), dec_path)
    good, good_path = results["good"]
    assert good["outcome"] == "accept" and cp.check_decision(good_path)
    assert results["borderline"][0]["outcome"] != "accept"  # 50/60 = 0.83, lower bound < 0.8: never a pass
    # an intact BLOCK record verifies; an altered record does not
    assert cp.check_decision(results["borderline"][1])
    tampered = json.loads(results["borderline"][1].read_text()) | {"outcome": "accept"}
    (tmp_path / "tampered.json").write_text(json.dumps(tampered))
    assert not cp.check_decision(tmp_path / "tampered.json")
    assert {x["digest"] for x in good["subjects"]} == {sha256_file(manifest)}
    dep = Deployments(reg)
    row = dep.promote("facts", s.id, good, Approval("owner", sha256_file(manifest), good["decision_digest"], "ok"))
    assert json.loads(json.dumps(row))["candidate"] == s.id
