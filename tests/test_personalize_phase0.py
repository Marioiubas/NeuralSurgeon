"""Regression tests for the Campaign IV Phase 0 source findings NS-01 to NS-05.

Each test states the finding it covers. Tests that need the real CodeProof CLI (0.33+,
for ``check-decision --keyring`` and ``attest``) run only when ``CODEPROOF_BIN`` or a
``codeproof`` on PATH is available; the rest use a fake verifier whose answers are fixed
per test, so the Python checks after CodeProof's are exercised in isolation.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pytest

from neuralsurgeon.personalize import (
    CandidateIdentity,
    Deployments,
    EvidenceBinding,
    Operation,
    PromotionRefused,
    Registry,
    Runtime,
    TrustAnchors,
    VerifiedPromotion,
    verify_promotion,
)
from neuralsurgeon.personalize import computemesh as cm
from neuralsurgeon.personalize.identity import legacy_problems
from neuralsurgeon.personalize.planner import Candidate, Requirements, lifecycle_cost, plan
from neuralsurgeon.personalize.promotion import make_request, report_digest
from neuralsurgeon.personalize.registry import canonical, strict_load

ROOT = Path(__file__).resolve().parents[1]
C3 = ROOT / "benchmarks/open_models/personalization/2026-12-17-campaign3/ws6"
NOW = 1_800_000_000.0  # fixed clock
POLICY = "sha256:" + "70" * 32
BASE = {
    "model": "Qwen/Qwen2.5-0.5B-Instruct",
    "revision": "7ae557604adf67be50417f59c2c2f167def9a775",
    "weights_digest": "sha256:" + "ab" * 32,
    "tokenizer_digest": "sha256:" + "cd" * 32,
}


def iso(t: float) -> str:
    return datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class FakeVerifier:
    """Stands in for CodeProof: fixed exit code for check-decision, fixed attestation answer."""

    def __init__(self, decision_rc: int = 0, attestation_ok: bool = True):
        self.decision_rc = decision_rc
        self.attestation_ok = attestation_ok
        self.calls: list[tuple] = []

    def check_decision(self, decision, keyring, revoked):
        self.calls.append(("check-decision", Path(decision).name))
        return self.decision_rc

    def verify_attestation(self, file, attestation, key, purpose):
        self.calls.append(("attest", purpose, Path(key).name))
        return self.attestation_ok


def art(reg: Registry, tmp: Path, name: str, data: bytes) -> str:
    f = tmp / name
    f.write_bytes(data)
    return reg.add_artifact(f)


def runtime(reg, tmp, **gen) -> Runtime:
    return Runtime(
        library_versions={"torch": "2.16.0", "transformers": "5.27.1", "peft": "0.22.0"},
        dtype="float32",
        device_class="cpu-x86_64",
        chat_template_digest=art(reg, tmp, "chat.jinja", b"{{ messages }}"),
        generation={"max_new_tokens": 128, "do_sample": False} | gen,
    )


def lora_retrieval(reg, tmp, *, adapter=b"adapter weights v1", producer="ns-campaign4", data_classes=("catalog",)):
    ops = (
        Operation(
            "adapter",
            {
                "adapter_weights": art(reg, tmp, "adapter.safetensors", adapter),
                "adapter_config": art(reg, tmp, "adapter_config.json", b'{"r": 8}'),
            },
            {"rank": 8, "alpha": 16},
        ),
        Operation(
            "retrieval",
            {
                "store": art(reg, tmp, "catalog.jsonl", b'{"sku": "A-1"}'),
                "retrieval_config": art(reg, tmp, "retrieval.json", b'{"method": "bm25", "k": 3}'),
            },
            {},
        ),
    )
    return CandidateIdentity(
        name="extraction-lora+retrieval",
        base=BASE,
        operations=ops,
        runtime=runtime(reg, tmp),
        producer=producer,
        data_classes=data_classes,
    )


# ---------------------------------------------------------------- NS-01 identity


def test_ns01_campaign3_winning_manifest_does_not_identify_the_adapter():
    m = strict_load((C3 / "registry/interventions/extraction-lora+retrieval@27d7679ec897.json").read_text())
    assert set(m["artifacts"]) == {"catalog"}  # the finding, as recorded
    p = legacy_problems(m)
    assert any("adapter artifact" in x for x in p)
    with pytest.raises(ValueError, match=r"not a neuralsurgeon\.intervention/v1"):
        CandidateIdentity.from_manifest(m)


def test_ns01_complete_identity_binds_every_component(tmp_path):
    reg = Registry(tmp_path / "reg")
    c = lora_retrieval(reg, tmp_path)
    assert c.problems() == []
    assert c.kind == "hybrid" and c.kinds == ("adapter", "retrieval")
    cid = reg.add_candidate(c)
    assert reg.get_candidate(cid) == c
    # the stored file's digest is the identity digest (what CodeProof's --model-file binds)
    assert "sha256:" + hashlib.sha256(reg.candidate_path(cid).read_bytes()).hexdigest() == c.digest
    # changing the adapter, the tokenizer, the chat template or a generation parameter is a new identity
    other = lora_retrieval(Registry(tmp_path / "r2"), tmp_path, adapter=b"adapter weights v2")
    assert other.digest != c.digest
    t = CandidateIdentity(**{**c.__dict__, "base": BASE | {"tokenizer_digest": "sha256:" + "ee" * 32}})
    assert t.digest != c.digest
    g = CandidateIdentity(
        **{
            **c.__dict__,
            "runtime": Runtime(**{**c.runtime.__dict__, "generation": {"max_new_tokens": 64, "do_sample": False}}),
        }
    )
    assert g.digest != c.digest


@pytest.mark.parametrize(
    "mutate, expect",
    [
        (
            lambda c: {
                "operations": (Operation("adapter", {"adapter_config": c.operations[0].artifacts["adapter_config"]}),)
            },
            "adapter_weights",
        ),
        (
            lambda c: {"operations": (Operation("retrieval", {"store": c.operations[1].artifacts["store"]}),)},
            "retrieval_config",
        ),
        (lambda c: {"base": {k: v for k, v in BASE.items() if k != "tokenizer_digest"}}, "tokenizer_digest"),
        (lambda c: {"producer": "unknown"}, "producer"),
        (lambda c: {"operations": (Operation("magic", {}),)}, "unknown kind"),
        (
            lambda c: {
                "runtime": Runtime(**{**c.runtime.__dict__, "generation": {"max_new_tokens": 8, "do_sample": True}})
            },
            "seed",
        ),
        (
            lambda c: {"runtime": Runtime(**{**c.runtime.__dict__, "library_versions": {"torch": "2.16.0"}})},
            "transformers",
        ),
        (lambda c: {"operations": (Operation("weight_delta", {"delta": "sha256:" + "11" * 32}),)}, "detach"),
        (lambda c: {"operations": (Operation("steering", {"vector": "not-a-digest"}),)}, "not a sha256"),
    ],
)
def test_ns01_incomplete_identities_are_refused(tmp_path, mutate, expect):
    reg = Registry(tmp_path / "reg")
    c = lora_retrieval(reg, tmp_path)
    bad = CandidateIdentity(**{**c.__dict__, **mutate(c)})
    assert any(expect in p for p in bad.problems()), bad.problems()
    with pytest.raises(ValueError, match="incomplete candidate identity"):
        reg.add_candidate(bad)


def test_ns01_registry_refuses_unstored_or_altered_artifacts_and_noncanonical_bytes(tmp_path):
    reg = Registry(tmp_path / "reg")
    c = lora_retrieval(reg, tmp_path)
    ghost = CandidateIdentity(
        **{**c.__dict__, "operations": (Operation("steering", {"vector": "sha256:" + "99" * 32}),)}
    )
    with pytest.raises(FileNotFoundError):
        reg.add_candidate(ghost)
    cid = reg.add_candidate(c)
    w = c.operations[0].artifacts["adapter_weights"]
    (reg.root / "artifacts" / w.replace(":", "_")).write_bytes(b"swapped adapter")
    with pytest.raises(FileNotFoundError, match="altered"):
        reg.get_candidate(cid)
    pretty = json.dumps(c.manifest(), indent=2).encode()
    with pytest.raises(ValueError, match="not canonical"):
        CandidateIdentity.from_bytes(pretty)
    with pytest.raises(ValueError, match="unexpected or missing keys"):
        CandidateIdentity.from_manifest(c.manifest() | {"kind": "adapter"})  # kind is derived, never declared


# ---------------------------------------------------------------- NS-02 promotion


class World:
    """A registered candidate, a decision about it, a report and a signed promotion request (all files)."""

    def __init__(self, tmp: Path, *, decided_at=NOW - 3600, outcome="accept", signed=True, evidence="signed"):
        self.tmp = tmp
        self.reg = Registry(tmp / "reg")
        self.cand = lora_retrieval(self.reg, tmp)
        self.cid = self.reg.add_candidate(self.cand)
        self.report = {
            "schema_version": "1.0.0",
            "subject": {"kind": "model", "name": self.cand.name, "digest": self.cand.digest},
            "checks": [
                {
                    "id": "model.exact_match",
                    "estimate": {
                        "metric": "exact_match",
                        "value": 0.95,
                        "lower": 0.87,
                        "upper": 0.98,
                        "confidence": 0.95,
                        "n": 60,
                        "trials": 1,
                        "method": "wilson",
                    },
                }
            ],
        }
        self.report_path = tmp / "report.json"
        self.report_path.write_text(json.dumps(self.report, indent=2))
        self.decision = {
            "outcome": outcome,
            "decided_at": iso(decided_at),
            "policy": {"name": "forma", "version": "1", "digest": POLICY},
            "subjects": [{"kind": "model", "name": self.cand.name, "digest": self.cand.digest}],
            "evidence": [{"path": "report.json", "digest": report_digest(self.report), "integrity": evidence}],
            "decision_digest": "sha256:" + "de" * 32,
        }
        if signed:
            self.decision["signature"] = {"algorithm": "ed25519", "key_id": "0" * 16, "signature_hex": "00"}
        self.decision_path = tmp / "decision.json"
        self.decision_path.write_text(json.dumps(self.decision))
        (tmp / "owner.pub.pem").write_text("public key")
        self.anchors = TrustAnchors(
            keyring=tmp / "keys.toml",
            approvers={"owner": tmp / "owner.pub.pem"},
            approved_policies=frozenset({POLICY}),
        )
        self.request(approver="owner")

    def request(self, *, approver="owner", lifetime=86400.0, issued=NOW - 60, **override):
        body = strict_load(
            make_request(
                alias="extraction",
                candidate=self.cand,
                decision=self.decision,
                approver=approver,
                reason="meets the extraction bar",
                lifetime_s=lifetime,
                nonce="n-1",
                now=issued,
            ).decode()
        )
        self.request_path = self.tmp / "request.json"
        self.request_path.write_bytes(canonical(body | override))
        self.att_path = self.tmp / "request.att.json"
        self.att_path.write_text("{}")

    def verify(self, verifier=None, **kw):
        return verify_promotion(
            registry=self.reg,
            alias=kw.pop("alias", "extraction"),
            candidate_id=kw.pop("candidate_id", self.cid),
            decision_path=self.decision_path,
            request_path=self.request_path,
            attestation_path=self.att_path,
            anchors=self.anchors,
            verifier=verifier or FakeVerifier(),
            now=NOW,
            **kw,
        )


def test_ns02_happy_path_and_promote_accepts_only_verified_promotions(tmp_path):
    w = World(tmp_path)
    v = w.verify()
    dep = Deployments(w.reg)
    row = dep.promote("extraction", v)
    assert row["candidate_digest"] == w.cand.digest and row["approver"] == "owner"
    with pytest.raises(PromotionRefused, match="already used"):
        dep.promote("extraction", v)  # a request is used once
    with pytest.raises(TypeError):
        dep.promote("extraction", {"outcome": "accept"})  # a caller-made dict is not evidence
    with pytest.raises(TypeError):
        VerifiedPromotion(**{**v.__dict__, "_token": None})  # only verify_promotion creates one


@pytest.mark.parametrize(
    "setup, expect",
    [
        (lambda w: FakeVerifier(decision_rc=2), "does not verify against the keyring"),
        (lambda w: FakeVerifier(decision_rc=1), "verified BLOCK"),
        (lambda w: FakeVerifier(attestation_ok=False), "signature does not verify"),
    ],
)
def test_ns02_codeproof_verdicts_are_enforced(tmp_path, setup, expect):
    w = World(tmp_path)
    with pytest.raises(PromotionRefused, match=expect):
        w.verify(setup(w))


@pytest.mark.parametrize(
    "world, expect",
    [
        ({"signed": False}, "unsigned"),
        ({"outcome": "escalate"}, "not accept"),
        ({"evidence": "sealed"}, "not signed"),
        ({"decided_at": NOW - 40 * 86400}, "stale"),
        ({"decided_at": NOW + 86400}, "future"),
    ],
)
def test_ns02_decision_content_is_checked_not_assumed(tmp_path, world, expect):
    w = World(tmp_path, **world)
    with pytest.raises(PromotionRefused, match=expect):
        w.verify()


def test_ns02_decision_about_another_candidate_or_unapproved_policy_is_refused(tmp_path):
    w = World(tmp_path)
    w.decision["subjects"][0]["digest"] = "sha256:" + "00" * 32
    w.decision_path.write_text(json.dumps(w.decision))
    with pytest.raises(PromotionRefused, match="exactly this candidate"):
        w.verify()
    w2 = World(tmp_path / "b")
    w2.anchors = TrustAnchors(w2.anchors.keyring, w2.anchors.approvers, frozenset({"sha256:" + "11" * 32}))
    with pytest.raises(PromotionRefused, match="not an approved policy"):
        w2.verify()


@pytest.mark.parametrize(
    "req, expect",
    [
        ({"approver": "ns-campaign4"}, "producer"),
        ({"approver": "agent"}, "automatic"),
        ({"approver": "mallory"}, "not a trusted approver"),
        ({"lifetime": 60.0, "issued": NOW - 3600}, "expired"),
        ({"lifetime": 30 * 86400.0}, "lifetime exceeds"),
        ({"candidate_digest": "sha256:" + "01" * 32}, "candidate_digest does not match"),
        ({"decision_digest": "sha256:" + "02" * 32}, "decision_digest does not match"),
        ({"policy_digest": "sha256:" + "03" * 32}, "policy_digest does not match"),
        ({"alias": "support"}, "alias does not match"),
        ({"extra": 1}, "does not follow"),
    ],
)
def test_ns02_approval_must_be_authentic_current_and_about_this_promotion(tmp_path, req, expect):
    w = World(tmp_path)
    keys = {k: req.pop(k) for k in ("approver", "lifetime", "issued") if k in req}
    w.request(**keys, **req)
    with pytest.raises(PromotionRefused, match=expect):
        w.verify()


def test_ns02_legacy_manifest_and_evidence_binding(tmp_path):
    w = World(tmp_path)
    with pytest.raises(PromotionRefused, match="not registered as a v1 identity"):
        w.verify(candidate_id="extraction-lora+retrieval@27d7679ec897")
    eb = EvidenceBinding(
        candidate_digest=w.cand.digest,
        dataset_digest="sha256:" + "a1" * 32,
        references_digest="sha256:" + "a2" * 32,
        predictions_digest="sha256:" + "a3" * 32,
        scorer={"name": "exact_json_fields", "version": "1"},
        policy_digest=POLICY,
        evaluator="ns-campaign4",  # the producer scoring its own candidate
    )
    with pytest.raises(PromotionRefused, match="evaluator must be named and differ"):
        w.verify(evidence=eb)
    ok = EvidenceBinding(**{**eb.__dict__, "evaluator": "codeproof-ci"})
    assert w.verify(evidence=ok).evidence_binding_digest == ok.digest


# ---------------------------------------------------------------- NS-03 / NS-05 planner


def req(**kw):
    return Requirements(min_accepted=0.8, correction_per_failure=0.01, **kw)


COST = {"training_s": 600.0, "search_s": 0.0, "eval_s": 60.0, "per_query_s": 1.0, "storage_bytes": 2e6}


def cand(w: World, **kw):
    return Candidate(w.cand, w.decision_path, w.report_path, dict(COST), **kw)


def test_ns03_rate_comes_from_signed_evidence_and_the_lower_bound_must_clear_the_bar(tmp_path):
    w = World(tmp_path)
    p = plan([cand(w)], req(), w.anchors, FakeVerifier(), now=NOW)
    assert p.recommended == w.cid
    assert p.eligible[0]["accepted_rate"] == 0.95 and p.eligible[0]["accepted_lower"] == 0.87
    # value 0.95 clears 0.9, the lower bound does not
    p = plan([cand(w)], Requirements(min_accepted=0.9, correction_per_failure=0.0), w.anchors, FakeVerifier(), now=NOW)
    assert p.recommended is None and "lower bound 0.870 < required 0.9" in p.ineligible[0]["reasons"]


def test_ns03_a_report_the_decision_did_not_use_is_not_evidence(tmp_path):
    w = World(tmp_path)
    doctored = json.loads(w.report_path.read_text())
    doctored["checks"][0]["estimate"]["lower"] = 0.99
    w.report_path.write_text(json.dumps(doctored))
    p = plan([cand(w)], req(), w.anchors, FakeVerifier(), now=NOW)
    assert p.recommended is None
    assert any("not signed evidence of this decision" in r for r in p.ineligible[0]["reasons"])


def test_ns03_a_hybrid_carries_the_restrictions_of_each_operation(tmp_path):
    reg = Registry(tmp_path / "reg")
    base = lora_retrieval(reg, tmp_path)
    gated = Operation("gated_memory", {"memory": art(reg, tmp_path, "mem.pt", b"keys+values")}, {"tau": 0.9})
    hyb = CandidateIdentity(
        **{
            **base.__dict__,
            "operations": (base.operations[1], gated),
            "data_classes": ("business_facts", "personal_data"),
        }
    )
    assert hyb.kind == "hybrid"
    w = World(tmp_path / "w")
    c = Candidate(hyb, w.decision_path, w.report_path, dict(COST))
    p = plan([c], req(facts_change_often=True), w.anchors, FakeVerifier(), now=NOW)
    why = " ".join(p.ineligible[0]["reasons"])
    assert "personal_data" in why and "gated_memory" in why  # the neural store inside the hybrid
    assert "facts change often" in why


def test_ns05_storage_and_correction_are_costed_and_change_the_ranking():
    r = req(volume=1000)
    t = lifecycle_cost(COST, 0.95, r)
    assert t is not None and t["storage"] > 0 and t["correction"] == pytest.approx(1000 * 0.05 * 0.01)
    assert t["total"] == pytest.approx(sum(v for k, v in t.items() if k != "total"))
    heavy = dict(COST, storage_bytes=5e12)  # 5 TB kept for a year dominates everything else
    t2 = lifecycle_cost(heavy, 0.95, r)
    assert t2 is not None and t2["total"] > 10 * t["total"]


@pytest.mark.parametrize(
    "cost, expect",
    [
        (dict(COST, storage_bytes=None), "storage_bytes not measured"),
        ({k: v for k, v in COST.items() if k != "search_s"}, "search_s not measured"),
        (dict(COST, per_query_s=float("nan")), "invalid"),
        (dict(COST, training_s=float("inf")), "invalid"),
        (dict(COST, eval_s=-1.0), "invalid"),
        (dict(COST, per_query_s=True), "invalid"),
        (dict(COST, gpu_s=3.0), "unknown cost terms"),
    ],
)
def test_ns05_invalid_or_missing_costs_make_a_candidate_ineligible(tmp_path, cost, expect):
    w = World(tmp_path)
    c = Candidate(w.cand, w.decision_path, w.report_path, cost)
    p = plan([c], req(), w.anchors, FakeVerifier(), now=NOW)
    assert p.recommended is None
    assert any(expect in r for r in p.ineligible[0]["reasons"])


def test_ns05_requirements_are_validated_and_none_is_a_valid_answer(tmp_path):
    w = World(tmp_path)
    with pytest.raises(ValueError, match="correction_per_failure"):
        plan([], Requirements(min_accepted=0.8, correction_per_failure=float("nan")), w.anchors, FakeVerifier())
    with pytest.raises(ValueError, match="volume"):
        plan([], req(volume=0), w.anchors, FakeVerifier())
    legacy = Candidate(None, None, None, dict(COST), label="extraction-lora+retrieval@27d7679ec897")
    p = plan([legacy], req(), w.anchors, FakeVerifier(), now=NOW)
    assert p.recommended is None and "legacy v0" in p.ineligible[0]["reasons"][0]


# ---------------------------------------------------------------- NS-04 ComputeMesh


def job(tmp: Path, **kw) -> cm.Job:
    d = tmp / "inputs"
    d.mkdir(exist_ok=True)
    (d / "train.jsonl").write_text(kw.pop("data", '{"x": 1}\n'))
    base = dict(
        name="lora-seed",
        command=["python", "train.py", "--seed", "{i}"],
        tasks=3,
        inputs=[f"{d}:data"],
        mem_mib=4096,
        timeout_s=3600,
        identity={"candidate": "sha256:" + "ab" * 32},
    )
    return cm.Job(**(base | kw))


def test_ns04_request_id_binds_input_contents_and_every_execution_requirement(tmp_path, monkeypatch):
    monkeypatch.setenv("CMESH_BIN", "/bin/true")
    a = job(tmp_path)
    assert job(tmp_path).request_id() == a.request_id()  # same workload, same key
    assert len(a.request_id()) <= 128
    # each key is taken when the variant is built: the key reflects the inputs' bytes at submission
    keys = [
        job(tmp_path, data='{"x": 2}\n').request_id(),  # same path, different bytes: the Campaign III hole
        job(tmp_path, mem_mib=8192).request_id(),
        job(tmp_path, timeout_s=60).request_id(),
        job(tmp_path, env={"OMP_NUM_THREADS": "4"}).request_id(),
        job(tmp_path, attempts=5).request_id(),
        job(tmp_path, collect=["out/*.json"]).request_id(),
        job(tmp_path, gpus=1).request_id(),
        job(tmp_path, require=["cuda"]).request_id(),
        job(tmp_path, isolation="broker", broker_policy="sha256:" + "bb" * 32).request_id(),
        job(tmp_path, identity={"candidate": "sha256:" + "ac" * 32}).request_id(),
    ]
    assert a.request_id() not in keys and len(set(keys)) == len(keys)
    argv = a.argv()
    assert "--json" in argv and argv[argv.index("--request-id") + 1] == a.request_id()


def test_ns04_secrets_isolation_and_symlinks(tmp_path, monkeypatch):
    monkeypatch.setenv("CMESH_BIN", "/bin/true")
    with pytest.raises(ValueError, match="secrets"):
        job(tmp_path, env={"HF_API_KEY": "x"}).argv()
    with pytest.raises(ValueError, match="broker policy digest"):
        job(tmp_path, isolation="broker").argv()
    with pytest.raises(ValueError, match="without isolation=broker"):
        job(tmp_path, broker_network=["hf"]).argv()
    (tmp_path / "inputs" / "link").symlink_to(tmp_path / "inputs" / "train.jsonl")
    with pytest.raises(ValueError, match="symlink"):
        job(tmp_path).request_id()


def test_ns04_json_documents_are_parsed_strictly():
    ok = '{"schema":"computemesh.cli/v1","kind":"submitted","job_id":12,"tasks":3,"job":null}\n'
    assert cm.parse_document(ok, {"submitted"})["job_id"] == 12
    for bad, expect in [
        ("", "no JSON document"),
        ("Submitted job 12\n", "not JSON"),
        (ok + ok, "more than one line"),
        ('{"schema":"computemesh.cli/v2","kind":"submitted"}', "unsupported schema"),
        ('{"schema":"computemesh.cli/v1","kind":"error","error":"no job 9"}', "no job 9"),
        ('{"schema":"computemesh.cli/v1","kind":"status"}', "unexpected document kind"),
    ]:
        with pytest.raises(cm.ComputeMeshError, match=expect):
            cm.parse_document(bad, {"submitted"})


def _jobdoc(**j):
    base = dict(id=7, state="succeeded", finished=True, durable=True, total=3, succeeded=3, failed=0, cancelled=0)
    return {"schema": "computemesh.cli/v1", "kind": "job", "job": base | j, "tasks": []}


def test_ns04_only_a_durable_fully_successful_job_is_a_result(tmp_path):
    assert cm.outcome(_jobdoc(), "sha256:x").ok
    # `cmesh wait` exits 0 for a user-cancelled job; that is not a result
    assert not cm.outcome(_jobdoc(state="cancelled", succeeded=2, cancelled=1), "sha256:x").ok
    assert not cm.outcome(_jobdoc(durable=False), "sha256:x").ok
    assert not cm.outcome(_jobdoc(state="failed", succeeded=2, failed=1), "sha256:x").ok
    with pytest.raises(cm.ComputeMeshError, match="not finished"):
        cm.outcome(_jobdoc(finished=False), "sha256:x")
    failed = cm.outcome(_jobdoc(state="failed", succeeded=2, failed=1), "sha256:x")
    with pytest.raises(cm.ComputeMeshError, match="fully successful"):
        cm.fetch(7, tmp_path / "out", failed)


# ---------------------------------------------------------------- real CodeProof chain

CODEPROOF = os.environ.get("CODEPROOF_BIN") or shutil.which("codeproof")


def _cp_version() -> tuple[int, ...]:
    if not CODEPROOF:
        return (0,)
    out = subprocess.run([CODEPROOF, "--version"], capture_output=True, text=True).stdout.split()
    import re

    m = re.match(r"(\d+)\.(\d+)\.(\d+)", out[-1] if out else "")  # "0.34.0", "1.0.0-rc.13"
    return tuple(int(x) for x in m.groups()) if m else (0,)


needs_cp = pytest.mark.skipif(
    _cp_version() < (0, 33, 0) or not shutil.which("openssl"),
    reason="needs codeproof >= 0.33 (keyring, attest) and openssl",
)


@needs_cp
def test_real_codeproof_signed_chain_promotes_and_forgeries_do_not(tmp_path, monkeypatch):
    from neuralsurgeon.personalize import codeproof as cp
    from neuralsurgeon.personalize.promotion import PURPOSE, CodeProofVerifier

    monkeypatch.setenv("CODEPROOF_BIN", CODEPROOF)
    for k in ("ci", "gate", "owner", "producer"):
        subprocess.run(["openssl", "genpkey", "-algorithm", "ed25519", "-out", tmp_path / f"{k}.pem"], check=True)
        subprocess.run(
            ["openssl", "pkey", "-in", tmp_path / f"{k}.pem", "-pubout", "-out", tmp_path / f"{k}.pub.pem"], check=True
        )
    (tmp_path / "keys.toml").write_text(
        '[[key]]\npublic_key = "ci.pub.pem"\nroles = ["evidence"]\n'
        '[[key]]\npublic_key = "gate.pub.pem"\nroles = ["decision"]\n'
    )
    reg = Registry(tmp_path / "reg")
    c = lora_retrieval(reg, tmp_path)
    cid = reg.add_candidate(c)
    ds = cp.write_jsonl(tmp_path / "ds.jsonl", [{"id": str(i), "input": i, "expected": "a"} for i in range(60)])
    pr = cp.write_jsonl(tmp_path / "pr.jsonl", [{"id": str(i), "output": "a"} for i in range(60)])
    pol = cp.forma_policy(tmp_path / "policy.toml", min_score=0.8, min_n=30)
    pdig = "sha256:" + hashlib.sha256(pol.read_bytes()).hexdigest()
    rep = tmp_path / "rep.json"
    cp.eval_model(
        dataset=ds,
        predictions=pr,
        model=c.name,
        manifest=reg.candidate_path(cid),
        task="t",
        out=rep,
        min_score=0.8,
        min_samples=30,
    )
    subprocess.run([CODEPROOF, "seal", rep, "--sign-key", tmp_path / "ci.pem"], check=True, capture_output=True)

    def gate(out, sign=True):
        a = [
            CODEPROOF,
            "gate",
            "--policy",
            pol,
            "--policy-digest",
            pdig,
            "--report",
            rep,
            "--keyring",
            tmp_path / "keys.toml",
            "--evidence-key",
            tmp_path / "ci.pub.pem",
            "--decision-out",
            out,
            "--format",
            "json",
        ]
        if sign:
            a += ["--sign-key", tmp_path / "gate.pem"]
        subprocess.run(a, capture_output=True)
        return json.loads(out.read_text())

    decision = gate(tmp_path / "dec.json")
    assert decision["outcome"] == "accept" and decision["subjects"][0]["digest"] == c.digest
    request = tmp_path / "req.json"
    request.write_bytes(
        make_request(
            alias="extraction",
            candidate=c,
            decision=decision,
            approver="owner",
            reason="ok",
            lifetime_s=3600,
            nonce="1",
            now=__import__("time").time(),
        )
    )

    def attest(key, purpose=PURPOSE):
        out = tmp_path / f"req.{key}.att.json"
        subprocess.run(
            [
                CODEPROOF,
                "attest",
                "sign",
                request,
                "--purpose",
                purpose,
                "--key",
                tmp_path / f"{key}.pem",
                "--output",
                out,
            ],
            check=True,
            capture_output=True,
        )
        return out

    anchors = TrustAnchors(
        keyring=tmp_path / "keys.toml",
        approvers={"owner": tmp_path / "owner.pub.pem"},
        approved_policies=frozenset({pdig}),
    )

    def verify(dec=tmp_path / "dec.json", att=None):
        return verify_promotion(
            registry=reg,
            alias="extraction",
            candidate_id=cid,
            decision_path=dec,
            request_path=request,
            attestation_path=att or attest("owner"),
            anchors=anchors,
            verifier=CodeProofVerifier(CODEPROOF),
        )

    v = verify()
    assert Deployments(reg).promote("extraction", v)["candidate_digest"] == c.digest
    # signed by someone else's key, or for another purpose
    with pytest.raises(PromotionRefused, match="signature does not verify"):
        verify(att=attest("producer"))
    with pytest.raises(PromotionRefused, match="signature does not verify"):
        verify(att=attest("owner", purpose="human-labels"))
    # an unsigned decision, and a signed one edited to ACCEPT
    with pytest.raises(PromotionRefused, match=r"does not verify against the keyring|unsigned"):
        verify(dec=_copy(gate(tmp_path / "unsigned.json", sign=False), tmp_path / "unsigned.json"))
    forged = dict(decision, outcome="accept", subjects=[{"kind": "model", "name": "x", "digest": c.digest}])
    forged["policy"] = dict(decision["policy"], version="2")
    with pytest.raises(PromotionRefused, match="does not verify against the keyring"):
        verify(dec=_copy(forged, tmp_path / "forged.json"))
    # the Campaign III decision itself: unsigned, so it can never promote
    c3 = C3 / "evidence/extraction-lora_retrieval_27d7679ec897.decision.json"
    rc = CodeProofVerifier(CODEPROOF).check_decision(c3, tmp_path / "keys.toml", None)
    assert rc not in (0, 1)


def _copy(doc: dict, path: Path) -> Path:
    path.write_text(json.dumps(doc))
    return path
