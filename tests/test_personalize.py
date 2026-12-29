"""neuralsurgeon.personalize, Campaign III (v0) records: registry immutability and the CodeProof round trip.

Planner, promotion and ComputeMesh tests after the Phase 0 fixes are in test_personalize_phase0.py.

The CodeProof round trip runs only when a codeproof binary is available
(CODEPROOF_BIN or PATH); everything else needs nothing but the standard library.
"""

from __future__ import annotations

import json
import os
import shutil

import pytest

from neuralsurgeon.personalize import BaseIdentity, InterventionSpec, Registry
from neuralsurgeon.personalize import codeproof as cp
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
