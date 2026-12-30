"""Regression tests for the 2026-12-30 security review of promotion and rollback.

Findings F1 to F16 are in ``docs/research/PROMOTION_SECURITY_REVIEW.md``. Each test names
the finding it covers and fails on the code that was reviewed (commit baf1c4b). The verifier
here stands in for CodeProof: it accepts exactly the bytes the test calls genuine, and it
can change the original files while it checks, as a producer who controls them could.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import os
import pickle
import stat
import sys
from pathlib import Path

import pytest
from test_personalize_phase0 import NOW, FakeVerifier, World, lora_retrieval

from neuralsurgeon.personalize import Deployments, PromotionRefused, Registry, verify_promotion
from neuralsurgeon.personalize import promotion as pm
from neuralsurgeon.personalize.identity import CandidateIdentity
from neuralsurgeon.personalize.promotion import CodeProofVerifier, make_request
from neuralsurgeon.personalize.registry import canonical, strict_load


def verify(w: World, verifier=None, **kw):
    args = dict(
        registry=w.reg,
        alias="extraction",
        candidate_id=w.cid,
        decision_path=w.decision_path,
        request_path=w.request_path,
        attestation_path=w.att_path,
        anchors=w.anchors,
        verifier=verifier or FakeVerifier(),
        now=NOW,
    )
    return verify_promotion(**(args | kw))


# ------------------------------------------------------------------ F1


class Swapping:
    """Accepts only genuine bytes, like a signature check, and swaps the producer's files while it
    runs: the decision to a forged one after it is checked, the request to the genuine one just
    before it is checked."""

    def __init__(self, decision_path, genuine_decision, forged_decision, request_path, genuine_request):
        self.d, self.gd, self.fd = decision_path, genuine_decision, forged_decision
        self.r, self.gr = request_path, genuine_request

    def check_decision(self, decision, keyring, revoked):
        ok = Path(decision).read_bytes() == self.gd
        self.d.write_bytes(self.fd)
        return 0 if ok else 2

    def verify_attestation(self, file, attestation, key, purpose):
        self.r.write_bytes(self.gr)
        return Path(file).read_bytes() == self.gr


def test_f1_the_bytes_checked_are_the_bytes_used(tmp_path):
    w = World(tmp_path)
    bad = lora_retrieval(w.reg, tmp_path, adapter=b"harmful adapter")
    bad_id = w.reg.add_candidate(bad)
    genuine_decision = w.decision_path.read_bytes()
    genuine_request = w.request_path.read_bytes()
    forged = w.decision | {"subjects": [{"kind": "model", "name": bad.name, "digest": bad.digest}]}
    forged_decision = json.dumps(forged).encode()
    forged_request = make_request(
        alias="extraction",
        candidate=bad,
        decision=forged,
        approver="owner",
        reason="meets the extraction bar",
        lifetime_s=86400.0,
        nonce="n-1",
        now=NOW - 60,
    )
    w.request_path.write_bytes(forged_request)  # what Python is shown first
    v = Swapping(w.decision_path, genuine_decision, forged_decision, w.request_path, genuine_request)
    with pytest.raises(PromotionRefused):
        verify(w, v, candidate_id=bad_id)
    # the genuine chain still passes the same verifier
    w.decision_path.write_bytes(genuine_decision)
    w.request_path.write_bytes(genuine_request)
    assert verify(w, Swapping(w.decision_path, genuine_decision, genuine_decision, w.request_path, genuine_request))


# ------------------------------------------------------------------ F2


def test_f2_file_names_reach_codeproof_as_absolute_paths(tmp_path, monkeypatch):
    out = tmp_path / "argv.json"
    tool = tmp_path / "codeproof"
    tool.write_text(f"#!{sys.executable}\nimport json, sys\njson.dump(sys.argv[1:], open({str(out)!r}, 'w'))\n")
    tool.chmod(tool.stat().st_mode | stat.S_IEXEC)
    monkeypatch.chdir(tmp_path)
    v = CodeProofVerifier(str(tool))
    v.check_decision(Path("--help"), Path("keys.toml"), Path("-h"))
    args = json.loads(out.read_text())
    assert args[0] == "check-decision" and not any(a.startswith("-") for a in (args[1], args[3], args[5]))
    v.verify_attestation(Path("-h"), Path("--help"), Path("k.pem"), "p")
    args = json.loads(out.read_text())
    assert all(os.path.isabs(a) for a in (args[2], args[6], args[8]))


def test_f15_a_tool_that_does_not_answer_counts_as_failed(tmp_path, monkeypatch):
    tool = tmp_path / "codeproof"
    tool.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(30)\n")
    tool.chmod(tool.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(pm, "TOOL_TIMEOUT_S", 0.5)
    v = CodeProofVerifier(str(tool))
    assert v.check_decision(tmp_path / "d", tmp_path / "k", None) not in (0, 1)
    assert v.verify_attestation(tmp_path / "r", tmp_path / "a", tmp_path / "k", "p") is False


# ------------------------------------------------------------------ F3 and F11


def promoted(tmp_path):
    w = World(tmp_path)
    dep = Deployments(w.reg)
    dep.promote("extraction", verify(w), now=NOW)
    return w, dep


def test_f3_a_line_separator_in_a_reason_does_not_break_the_log(tmp_path):
    w, dep = promoted(tmp_path)
    dep.rollback("extraction", "owner", "undo\u2028this\x85now")
    assert dep.current("extraction") is None and dep.history("extraction")[-1]["reason"] == "undo\u2028this\x85now"
    assert b"\xe2\x80\xa8" not in dep.log.read_bytes()  # rows are written in ASCII


def test_f3_rows_an_older_version_wrote_with_a_line_separator_still_read(tmp_path):
    w, dep = promoted(tmp_path)
    row = dep.history("extraction")[0] | {"reason": "a\u2028b"}
    dep.log.write_bytes(canonical(row) + b"\n")
    assert dep.current("extraction") == w.cid


def test_f3_a_candidate_name_with_a_line_separator_is_refused(tmp_path):
    w = World(tmp_path)
    c = dataclasses.replace(w.cand, name="b\u2028")
    assert any("name may hold only" in p for p in c.problems())


def test_f11_an_unfinished_row_does_not_disable_the_log(tmp_path):
    w, dep = promoted(tmp_path)
    with dep.log.open("ab") as f:
        f.write(b'{"alias":"extraction","action":"rollb')
    assert dep.current("extraction") == w.cid  # the unfinished row is not a row
    dep.rollback("extraction", "owner", "r")
    assert dep.current("extraction") is None
    assert dep.log.with_name("deployments.jsonl.torn").read_bytes() == b'{"alias":"extraction","action":"rollb\n'
    assert [r["action"] for r in dep.history("extraction")] == ["promote", "rollback"]


def test_f11_a_row_without_its_newline_is_not_joined_to_the_next(tmp_path):
    w, dep = promoted(tmp_path)
    dep.log.write_bytes(dep.log.read_bytes()[:-1])
    assert dep.current("extraction") is None  # the promotion did not finish
    w.request(nonce="n-2")
    dep.promote("extraction", verify(w), now=NOW)  # the next row is not joined to the cut one
    assert [r["action"] for r in dep.history("extraction")] == ["promote"]


def test_f11_a_failed_write_leaves_the_log_as_it_was(tmp_path, monkeypatch):
    w, dep = promoted(tmp_path)
    before = dep.log.read_bytes()

    def full(fd):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "fsync", full)
    with pytest.raises(OSError, match="No space"):
        dep.rollback("extraction", "owner", "r")
    assert dep.log.read_bytes() == before


# ------------------------------------------------------------------ F4 and F5


def test_f4_promote_refuses_a_stored_candidate_with_another_digest(tmp_path, monkeypatch):
    w = World(tmp_path)
    v = verify(w)
    other = lora_retrieval(w.reg, tmp_path, adapter=b"harmful adapter")
    w.reg.add_candidate(other)
    monkeypatch.setattr(w.reg, "get_candidate", lambda cid: other)  # as after a 48-bit id collision
    with pytest.raises(PromotionRefused, match="digest differs"):
        Deployments(w.reg).promote("extraction", v, now=NOW)


def test_f4_deployed_checks_the_logged_digest(tmp_path, monkeypatch):
    w, dep = promoted(tmp_path)
    assert dep.deployed("extraction").digest == w.cand.digest
    other = lora_retrieval(w.reg, tmp_path, adapter=b"harmful adapter")
    monkeypatch.setattr(w.reg, "get_candidate", lambda cid: other)
    with pytest.raises(ValueError, match="digest differs"):
        dep.deployed("extraction")


@pytest.mark.parametrize("name", ["../../escaped", "/abs/path", "a/b", ".hidden", "", "x" * 101, "a b"])
def test_f5_a_candidate_name_cannot_be_a_path(tmp_path, name):
    w = World(tmp_path)
    c = dataclasses.replace(w.cand, name=name)
    assert c.problems()
    with pytest.raises(ValueError):
        w.reg.add_candidate(c)


@pytest.mark.parametrize("cid", ["../../x@0123456789ab", "/tmp/x@0123456789ab", "x", "x@0123456789abc"])
def test_f5_a_candidate_id_cannot_name_a_file_outside_the_registry(tmp_path, cid):
    with pytest.raises(ValueError, match="not a candidate id"):
        Registry(tmp_path / "reg").candidate_path(cid)


def test_f5_names_used_so_far_are_still_accepted(tmp_path):
    w = World(tmp_path)
    for name in ("extraction-lora+retrieval", "c", "j", "lora-seed", "v1.2_final"):
        assert dataclasses.replace(w.cand, name=name).problems() == []


# ------------------------------------------------------------------ F6 and F7


def test_f6_only_the_object_verify_promotion_returned_is_accepted(tmp_path):
    w = World(tmp_path)
    v = verify(w)
    dep = Deployments(w.reg)
    for fake in (dataclasses.replace(v), dataclasses.replace(v, alias="payments")):
        with pytest.raises(TypeError):
            dep.promote(fake.alias, fake, now=NOW)
    for make in (pickle.dumps, copy.copy, copy.deepcopy):
        with pytest.raises(TypeError):
            make(v)
    assert dep.promote("extraction", v, now=NOW)["candidate_digest"] == w.cand.digest


def test_f7_promote_refuses_once_the_request_has_expired(tmp_path):
    w = World(tmp_path)
    v = verify(w)
    with pytest.raises(PromotionRefused, match="expired"):
        Deployments(w.reg).promote("extraction", v, now=v.expires_at)
    with pytest.raises(PromotionRefused, match="expired"):
        Deployments(w.reg).promote("extraction", v, now=math.nan)


def test_f7_promote_refuses_another_registry(tmp_path):
    w = World(tmp_path)
    v = verify(w)
    other = Registry(tmp_path / "other")
    with pytest.raises(PromotionRefused, match="another registry"):
        Deployments(other).promote("extraction", v, now=NOW)


# ------------------------------------------------------------------ F8 and F9


@pytest.mark.parametrize("approver", ["owner\u200b", "github-actions", "agent-1", "claude", "ci", "release[bot]"])
def test_f8_hidden_characters_and_automatic_names_cannot_approve(tmp_path, approver):
    w = World(tmp_path)
    w.anchors = dataclasses.replace(w.anchors, approvers={approver: w.tmp / "owner.pub.pem"})
    w.request(approver=approver)
    with pytest.raises(PromotionRefused, match="automatic or anonymous"):
        verify(w)


def test_f8_the_producer_is_recognised_in_another_spelling(tmp_path):
    w = World(tmp_path)
    cand = lora_retrieval(w.reg, tmp_path, producer="ＯＷＮＥＲ")  # full-width letters
    w.cand, w.cid = cand, w.reg.add_candidate(cand)
    w.decision["subjects"][0]["digest"] = cand.digest
    w.decision_path.write_text(json.dumps(w.decision))
    w.request(approver="owner")
    with pytest.raises(PromotionRefused, match="producer of a candidate cannot approve"):
        verify(w)


@pytest.mark.parametrize("who, reason", [("agent", "r"), ("", "r"), ("owner\u200b", "r"), ("owner", " ")])
def test_f9_rollback_needs_a_named_person_and_a_reason(tmp_path, who, reason):
    w, dep = promoted(tmp_path)
    with pytest.raises((PermissionError, ValueError)):
        dep.rollback("extraction", who, reason)
    assert dep.current("extraction") == w.cid


def test_f9_a_rollback_row_says_it_was_not_authenticated(tmp_path):
    w, dep = promoted(tmp_path)
    assert dep.rollback("extraction", "owner", "r")["authenticated"] is False


# ------------------------------------------------------------------ F10


def test_f10_a_time_that_is_not_a_number_is_refused(tmp_path):
    w = World(tmp_path)
    for t in (math.nan, math.inf):
        with pytest.raises(PromotionRefused, match="not a finite number"):
            verify(w, now=t)
    w.anchors = dataclasses.replace(w.anchors, max_evidence_age_s=math.inf)
    with pytest.raises(PromotionRefused, match="positive finite"):
        verify(w)


def test_f10_the_log_shows_what_was_trusted(tmp_path):
    w, dep = promoted(tmp_path)
    row = dep.history("extraction")[0]
    assert row["checked_at"] == NOW and row["expires_at"] > NOW
    assert row["trust"]["approved_policies"] == sorted(w.anchors.approved_policies)
    assert row["trust"]["approver_key_digest"].startswith("sha256:")


# ------------------------------------------------------------------ F14 and F15


def test_f14_a_request_that_is_not_canonical_is_refused(tmp_path):
    w = World(tmp_path)
    w.request_path.write_text(json.dumps(strict_load(w.request_path.read_text()), indent=1))
    with pytest.raises(PromotionRefused, match="canonical"):
        verify(w)


@pytest.mark.parametrize(
    "override, expect",
    [
        ({"nonce": ""}, "no nonce"),
        ({"nonce": None}, "no nonce"),
        ({"reason": " "}, "no reason"),
        ({"reason": True}, "no reason"),
    ],
)
def test_f14_request_fields_are_checked_exactly(tmp_path, override, expect):
    w = World(tmp_path)
    w.request(**override)
    with pytest.raises(PromotionRefused, match=expect):
        verify(w)


def test_f14_a_request_expires_at_its_expiry_time(tmp_path):
    w = World(tmp_path)
    exp = strict_load(w.request_path.read_text())["expires_at"]
    with pytest.raises(PromotionRefused, match="expired"):
        verify(w, now=pm._ts(exp))


@pytest.mark.parametrize(
    "gen, expect",
    [
        ({"do_sample": "yes"}, "do_sample must be true or false"),
        ({"do_sample": 1}, "do_sample must be true or false"),
        ({"max_new_tokens": True}, "max_new_tokens must be a positive integer"),
        ({"do_sample": True, "seed": True}, "seed"),
    ],
)
def test_f14_generation_parameters_have_exact_types(tmp_path, gen, expect):
    w = World(tmp_path)
    rt = dataclasses.replace(w.cand.runtime, generation=w.cand.runtime.generation | gen)
    assert any(expect in p for p in dataclasses.replace(w.cand, runtime=rt).problems())


def test_f14_a_digest_with_a_trailing_newline_is_not_a_digest(tmp_path):
    w = World(tmp_path)
    c = dataclasses.replace(w.cand, base=w.cand.base | {"weights_digest": "sha256:" + "ab" * 32 + "\n"})
    assert any("weights_digest is not a sha256 digest" in p for p in c.problems())


@pytest.mark.parametrize(
    "write",
    [
        lambda w: w.request_path.write_text("[1, 2]"),
        lambda w: w.decision_path.write_text(json.dumps(w.decision | {"subjects": "text"})),
        lambda w: w.decision_path.write_text(json.dumps(w.decision | {"policy": "text"})),
        lambda w: w.decision_path.write_text("[" * 100000 + "]" * 100000),
        lambda w: w.request_path.write_bytes(b"\xff\xfe"),
    ],
)
def test_f15_malformed_input_is_a_refusal(tmp_path, write):
    w = World(tmp_path)
    write(w)
    with pytest.raises(PromotionRefused):
        verify(w)


def test_f15_a_missing_tool_is_a_refusal(tmp_path, monkeypatch):
    w = World(tmp_path)
    monkeypatch.delenv("CODEPROOF_BIN", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(PromotionRefused, match="CodeProof not available"):
        verify_promotion(
            registry=w.reg,
            alias="extraction",
            candidate_id=w.cid,
            decision_path=w.decision_path,
            request_path=w.request_path,
            attestation_path=w.att_path,
            anchors=w.anchors,
            now=NOW,
        )


# ------------------------------------------------------------------ F16


def test_f16_the_checks_say_what_was_not_compared(tmp_path):
    v = verify(World(tmp_path))
    assert any("not compared with files" in c for c in v.checks)


def test_identity_round_trip_unchanged(tmp_path):
    """The fixes change no manifest: the same candidate has the same id and digest."""
    w = World(tmp_path)
    assert CandidateIdentity.from_bytes(w.cand.manifest_bytes()) == w.cand
    assert w.cid == w.cand.id


# ------------------------------------------------------------------ F2 with the real CodeProof

CODEPROOF = os.environ.get("CODEPROOF_BIN") or __import__("shutil").which("codeproof")


@pytest.mark.skipif(not CODEPROOF, reason="needs the real codeproof")
def test_f2_option_names_do_not_pass_the_real_codeproof(tmp_path, monkeypatch):
    """The real tool exits 0 for ``--help`` where a file name goes (checked on 1.0.0-rc.13).
    Files with such names, given as relative paths, must not pass the signature checks."""
    w = World(tmp_path)
    (tmp_path / "keys.toml").write_text('[[key]]\npublic_key = "gate.pub.pem"\nroles = ["decision"]\n')
    for src, name in ((w.decision_path, "--help"), (w.request_path, "-h"), (w.att_path, "--version")):
        (tmp_path / name).write_bytes(src.read_bytes())
    monkeypatch.chdir(tmp_path)
    with pytest.raises(PromotionRefused, match="does not verify"):
        verify(
            w,
            CodeProofVerifier(CODEPROOF),
            decision_path=Path("--help"),
            request_path=Path("-h"),
            attestation_path=Path("--version"),
        )
