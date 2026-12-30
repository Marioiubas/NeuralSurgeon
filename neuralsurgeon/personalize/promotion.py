"""Secure promotion contract (fixes source finding NS-02).

Campaign III's ``Deployments.promote`` accepted a decision dictionary "whose integrity the
caller has checked" and an approver given as a plain string. Here promotion verifies
everything itself and refuses unless all of the following hold:

1. **Candidate identity.** The candidate is a complete v1 identity (NS-01) re-read from the
   registry, with every stored artifact still matching its digest. Legacy v0 manifests are
   refused.
2. **Decision integrity and origin.** ``codeproof check-decision --keyring`` exits 0: the
   decision is intact, its outcome is ACCEPT, and it is signed by a key that holds the
   ``decision`` role in the pinned keyring (and every key it relied on was valid at
   ``decided_at``). An unsigned decision, a BLOCK or a record that does not verify is refused.
3. **What was decided.** The decision is about exactly one subject, this candidate's digest;
   its policy digest is one the deployment owner approved; every piece of evidence it used
   is graded ``signed``; it is no older than ``max_evidence_age``.
4. **Evidence binding** (optional but recorded): when an :class:`EvidenceBinding` is given, it
   names this candidate, the decision's policy, and an evaluator other than the producer.
5. **Authenticated approval.** A promotion request (``neuralsurgeon.promotion-request/v1``)
   names the alias, candidate digest, decision digest, policy digest, approver, reason and an
   expiry. It carries a CodeProof attestation (``codeproof attest sign --purpose
   forma-promotion``) whose signature verifies against the public key the trust anchors
   list for that approver. The approver is not the candidate's producer, the request is
   unexpired, and a request is used once.

Every input file is read once, into a private folder; CodeProof checks those copies and
Python parses the same bytes, so a file changed during verification cannot pass one check
with one content and the next with another.

Only :func:`verify_promotion` creates a :class:`VerifiedPromotion`, and
``Deployments.promote`` accepts nothing else: not a copy, not an unpickled one, and not one
whose request has expired since. This registry records a local deployment
pointer; in Noetform, IntelligenceOS owns the deployment state, authorisation and rollback.
Nothing here promotes automatically.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
import weakref
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .identity import DIGEST, CandidateIdentity, EvidenceBinding, person
from .registry import Registry, canonical, strict_load

REQUEST_SCHEMA = "neuralsurgeon.promotion-request/v1"
PURPOSE = "forma-promotion"
REQUEST_KEYS = {
    "schema",
    "alias",
    "candidate_id",
    "candidate_digest",
    "decision_digest",
    "policy_digest",
    "approver",
    "reason",
    "requested_at",
    "expires_at",
    "nonce",
}
AUTOMATIC = {"", "agent", "auto", "automatic", "system", "bot", "ci", "assistant", "claude", "llm", "github-actions"}
#: the most bytes read from one input file
MAX_INPUT_BYTES = 16 << 20
#: seconds CodeProof may take for one check before it counts as failed
TOOL_TIMEOUT_S = 60


def automatic(name: str) -> bool:
    """True for a normalised name (see ``identity.person``) that names a process, not a person.

    A short list and a few patterns: it catches the usual names, not every one. Who counts as
    a human approver is decided by the trust anchors, which the deployment owner writes."""
    return name in AUTOMATIC or name.startswith(("agent", "bot-")) or name.endswith(("-bot", "[bot]"))


class PromotionRefused(PermissionError):
    def __init__(self, reasons: list[str]):
        super().__init__("promotion refused: " + "; ".join(reasons))
        self.reasons = reasons


@dataclass(frozen=True)
class TrustAnchors:
    """Supplied by the deployment owner, never by the candidate's producer.

    ``keyring``: CodeProof ``keys.toml`` (roles ``decision``, ``evidence``).
    ``approvers``: approver name -> Ed25519 public key PEM of that approver.
    ``approved_policies``: policy digests the owner accepts for this deployment.
    """

    keyring: Path
    approvers: dict[str, Path]
    approved_policies: frozenset[str]
    max_evidence_age_s: float = 30 * 86400
    max_request_lifetime_s: float = 7 * 86400
    revoked: Path | None = None


class CodeProofVerifier:
    """Runs the two CodeProof checks promotion relies on. Replaceable in tests."""

    def __init__(self, binary: str | None = None):
        from . import codeproof

        self._bin = binary or codeproof.binary()

    def _run(self, args: list[str]) -> int:
        try:
            return subprocess.run(args, capture_output=True, text=True, check=False, timeout=TOOL_TIMEOUT_S).returncode
        except subprocess.TimeoutExpired:
            return -1

    def check_decision(self, decision: Path, keyring: Path, revoked: Path | None) -> int:
        """0: intact, signed ACCEPT; 1: intact, signed BLOCK; anything else (also no answer in
        ``TOOL_TIMEOUT_S``): does not verify. Paths are passed absolute, so a file name that
        starts with ``-`` cannot be read as an option."""
        args = [self._bin, "check-decision", _abs(decision), "--keyring", _abs(keyring)]
        if revoked is not None:
            args += ["--revoked", _abs(revoked)]
        return self._run(args)

    def verify_attestation(self, file: Path, attestation: Path, key: Path, purpose: str) -> bool:
        args = [
            self._bin,
            "attest",
            "verify",
            _abs(file),
            "--purpose",
            purpose,
            "--key",
            _abs(key),
            "--attestation",
            _abs(attestation),
        ]
        return self._run(args) == 0

    def describe(self) -> str:
        return f"codeproof at {self._bin}"


def _abs(p: Path | str) -> str:
    return os.path.abspath(os.fspath(p))


@contextlib.contextmanager
def _private_copies(**files: Path) -> Iterator[dict[str, tuple[Path, bytes]]]:
    """Read each file once and write the bytes to a new folder only this process can read.

    Yields name -> (copy, bytes). Checks run on the copies and parse the same bytes."""
    d = Path(tempfile.mkdtemp(prefix="ns-promotion-"))
    try:
        out = {}
        for name, src in files.items():
            with open(src, "rb") as f:
                data = f.read(MAX_INPUT_BYTES + 1)
            if len(data) > MAX_INPUT_BYTES:
                raise ValueError(f"{name} is larger than {MAX_INPUT_BYTES} bytes")
            copy = d / f"{name}.json"
            copy.write_bytes(data)
            out[name] = (copy, data)
        yield out
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _digest(path: Path | None) -> str | None:
    """The digest of a trust file, for the log; None when there is none (a missing keyring
    already makes CodeProof's check fail)."""
    if path is None:
        return None
    try:
        with open(path, "rb") as f:
            return "sha256:" + hashlib.sha256(f.read()).hexdigest()
    except OSError:
        return None


_TOKEN = object()
_ISSUED: weakref.WeakSet = weakref.WeakSet()


@dataclass(frozen=True, eq=False)
class VerifiedPromotion:
    alias: str
    candidate_id: str
    candidate_digest: str
    decision_digest: str
    policy_digest: str
    approver: str
    reason: str
    request_digest: str
    evidence_binding_digest: str | None
    checks: tuple[str, ...]
    expires_at: float
    registry: str
    checked_at: float
    trust: dict
    _token: Any = field(repr=False, compare=False, default=None)

    def __post_init__(self):
        if self._token is not _TOKEN:
            raise TypeError("VerifiedPromotion is created only by verify_promotion()")

    def __reduce__(self):
        raise TypeError("a VerifiedPromotion cannot be pickled or copied: verify again")

    def record(self) -> dict:
        return {
            "alias": self.alias,
            "candidate": self.candidate_id,
            "candidate_digest": self.candidate_digest,
            "decision_digest": self.decision_digest,
            "policy_digest": self.policy_digest,
            "approver": self.approver,
            "reason": self.reason,
            "request_digest": self.request_digest,
            "evidence_binding_digest": self.evidence_binding_digest,
            "checks": list(self.checks),
            "expires_at": self.expires_at,
            "checked_at": self.checked_at,
            "trust": dict(self.trust),
        }


def _issue(**fields: Any) -> VerifiedPromotion:
    v = VerifiedPromotion(**fields, _token=_TOKEN)
    _ISSUED.add(v)
    return v


def issued(v: object) -> bool:
    """True only for the very object :func:`verify_promotion` returned, in this process."""
    return isinstance(v, VerifiedPromotion) and v in _ISSUED


def _ts(s: Any) -> float | None:
    if not isinstance(s, str):
        return None
    try:
        t = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None
    if t.tzinfo is None:
        return None
    return t.timestamp()


def make_request(
    *,
    alias: str,
    candidate: CandidateIdentity,
    decision: dict,
    approver: str,
    reason: str,
    lifetime_s: float,
    nonce: str,
    now: float,
) -> bytes:
    """Canonical promotion-request bytes, for the approver to sign with ``codeproof attest sign``."""

    def iso(t: float) -> str:
        return datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    return canonical(
        {
            "schema": REQUEST_SCHEMA,
            "alias": alias,
            "candidate_id": candidate.id,
            "candidate_digest": candidate.digest,
            "decision_digest": decision.get("decision_digest"),
            "policy_digest": (decision.get("policy") or {}).get("digest"),
            "approver": approver,
            "reason": reason,
            "requested_at": iso(now),
            "expires_at": iso(now + lifetime_s),
            "nonce": nonce,
        }
    )


def report_digest(report: dict) -> str:
    """The digest CodeProof's gate records for an acceptance report: SHA-256 of its
    canonical JSON (sorted keys, no whitespace, seal included)."""
    data = json.dumps(report, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return "sha256:" + hashlib.sha256(data.encode()).hexdigest()


def verify_decision(
    cand: CandidateIdentity,
    decision_path: Path,
    anchors: TrustAnchors,
    verifier: CodeProofVerifier,
    now: float,
) -> tuple[dict, list[str], list[str]]:
    """Shared by promotion and the planner: (decision, reasons it is unusable, checks passed)."""
    why: list[str] = []
    checks: list[str] = []
    if not _finite(now):
        return {}, ["the time given is not a finite number"], checks
    try:
        with _private_copies(decision=decision_path) as c:
            copy, data = c["decision"]
            rc = verifier.check_decision(copy, anchors.keyring, anchors.revoked)
    except (OSError, ValueError) as e:
        return {}, [f"decision unreadable: {e}"], checks
    if rc == 0:
        checks.append("codeproof check-decision --keyring: intact, signed ACCEPT")
    elif rc == 1:
        why.append("decision is a verified BLOCK")
    else:
        why.append(f"decision does not verify against the keyring (check-decision exit {rc})")
    try:
        decision = strict_load(data.decode())
    except (UnicodeDecodeError, ValueError, RecursionError) as e:
        return {}, [*why, f"decision unreadable: {e}"], checks
    shape = _shape_problems(decision)
    if shape:
        return {}, [*why, *shape], checks
    if decision.get("outcome") != "accept":
        why.append(f"decision outcome {decision.get('outcome')!r}, not accept")
    if not decision.get("signature"):
        why.append("decision is unsigned")
    subjects = decision.get("subjects") or []
    if len(subjects) != 1 or subjects[0].get("digest") != cand.digest:
        why.append("decision is not about exactly this candidate's v1 identity digest")
    policy_digest = (decision.get("policy") or {}).get("digest")
    if policy_digest not in anchors.approved_policies:
        why.append(f"policy {policy_digest} is not an approved policy for this deployment")
    ev = decision.get("evidence") or []
    if not ev:
        why.append("decision lists no evidence")
    for item in ev:
        if item.get("integrity") != "signed":
            why.append(f"evidence {item.get('path')} is {item.get('integrity')!r}, not signed")
    decided = _ts(decision.get("decided_at"))
    if decided is None:
        why.append("decision is undated")
    elif now - decided > anchors.max_evidence_age_s:
        why.append(f"decision is stale ({(now - decided) / 86400:.1f} days old)")
    elif decided > now + 300:
        why.append("decision is dated in the future")
    if not why:
        checks.append("decision names this candidate, an approved policy and signed evidence")
    return decision, why, checks


def _finite(x: object) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _shape_problems(decision: object) -> list[str]:
    """Why a parsed decision does not have the shape the checks read."""
    if not isinstance(decision, dict):
        return ["decision is not a JSON object"]
    p = []
    if not isinstance(decision.get("subjects") or [], list) or not all(
        isinstance(x, dict) for x in decision.get("subjects") or []
    ):
        p.append("decision subjects are not a list of objects")
    if not isinstance(decision.get("policy") or {}, dict):
        p.append("decision policy is not an object")
    if not isinstance(decision.get("evidence") or [], list) or not all(
        isinstance(x, dict) for x in decision.get("evidence") or []
    ):
        p.append("decision evidence is not a list of objects")
    return p


def measured_estimate(
    cand: CandidateIdentity, decision: dict, report_path: Path, metric: str
) -> tuple[dict | None, list[str]]:
    """The metric's estimate from a report the decision provably used (NS-03).

    The report's canonical digest must be one the decision lists as signed evidence, the
    report must be about this candidate, and the estimate must be finite and in range."""
    why: list[str] = []
    try:
        rep = strict_load(report_path.read_text())
    except (OSError, ValueError) as e:
        return None, [f"report unreadable: {e}"]
    d = report_digest(rep)
    signed = {e.get("digest") for e in decision.get("evidence") or [] if e.get("integrity") == "signed"}
    if d not in signed:
        why.append("report is not signed evidence of this decision (digest not listed)")
    if (rep.get("subject") or {}).get("digest") != cand.digest:
        why.append("report is about a different subject digest")
    est = None
    for c in rep.get("checks") or []:
        estimate = c.get("estimate") or {}
        if estimate.get("metric") == metric:
            est = estimate
    if est is None:
        return None, [*why, f"report has no estimate for {metric!r}"]
    for k in ("value", "lower", "upper", "confidence"):
        v = est.get(k)
        if not (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and 0 <= v <= 1):
            why.append(f"estimate {k} invalid ({v!r})")
    n = est.get("n")
    if not (isinstance(n, int) and not isinstance(n, bool) and n > 0):
        why.append(f"estimate n invalid ({n!r})")
    return (None if why else est), why


def verify_promotion(
    *,
    registry: Registry,
    alias: str,
    candidate_id: str,
    decision_path: Path,
    request_path: Path,
    attestation_path: Path,
    anchors: TrustAnchors,
    verifier: CodeProofVerifier | None = None,
    evidence: EvidenceBinding | None = None,
    used_requests: Callable[[], set[str]] | None = None,
    now: float | None = None,
) -> VerifiedPromotion:
    """Check every promotion condition; raise :class:`PromotionRefused` with every failed reason.

    Malformed input of any kind is a refusal, never a different error."""
    try:
        return _verify_promotion(
            registry=registry,
            alias=alias,
            candidate_id=candidate_id,
            decision_path=decision_path,
            request_path=request_path,
            attestation_path=attestation_path,
            anchors=anchors,
            verifier=verifier,
            evidence=evidence,
            used_requests=used_requests,
            now=now,
        )
    except PromotionRefused:
        raise
    except (TypeError, AttributeError, KeyError, ValueError, RecursionError, OSError) as e:
        raise PromotionRefused([f"input malformed or unreadable: {type(e).__name__}: {e}"]) from e


def _verify_promotion(
    *,
    registry: Registry,
    alias: str,
    candidate_id: str,
    decision_path: Path,
    request_path: Path,
    attestation_path: Path,
    anchors: TrustAnchors,
    verifier: CodeProofVerifier | None,
    evidence: EvidenceBinding | None,
    used_requests: Callable[[], set[str]] | None,
    now: float | None,
) -> VerifiedPromotion:
    import time

    now = time.time() if now is None else now
    if not _finite(now):
        raise PromotionRefused(["the time given is not a finite number"])
    for k in ("max_evidence_age_s", "max_request_lifetime_s"):
        if not (_finite(getattr(anchors, k)) and getattr(anchors, k) > 0):
            raise PromotionRefused([f"trust anchors {k} is not a positive finite number"])
    try:
        verifier = verifier or CodeProofVerifier()
    except FileNotFoundError as e:
        raise PromotionRefused([f"CodeProof not available: {e}"]) from e
    why: list[str] = []
    checks: list[str] = []

    # 1. candidate
    try:
        cand = registry.get_candidate(candidate_id)
        checks.append(
            "candidate identity complete and its stored artifacts verify "
            "(base weights and tokenizer are pinned by digest, not compared with files)"
        )
    except FileNotFoundError as e:
        raise PromotionRefused([f"candidate not registered as a v1 identity or artifact missing: {e}"]) from e
    except (ValueError, OSError) as e:
        raise PromotionRefused([f"candidate identity invalid: {e}"]) from e

    # 2-3. decision integrity, signer role and content (read once, inside verify_decision)
    decision, dwhy, dchecks = verify_decision(cand, decision_path, anchors, verifier, now)
    why += dwhy
    checks += dchecks
    policy_digest = (decision.get("policy") or {}).get("digest")

    # 4. evidence binding: declared by the caller, not signed
    eb_digest = None
    if evidence is not None:
        p = evidence.problems(cand)
        if evidence.policy_digest != policy_digest:
            p.append("evidence binding names a different policy than the decision")
        why += [f"evidence binding: {x}" for x in p]
        eb_digest = evidence.digest
        if not p:
            checks.append("evidence binding (declared by the caller, not signed) is consistent")

    # 5. authenticated approval: request and attestation read once; CodeProof checks the copies
    with _private_copies(request=request_path, attestation=attestation_path) as c:
        req_copy, req_bytes = c["request"]
        att_copy, _ = c["attestation"]
        try:
            req = strict_load(req_bytes.decode())
        except (UnicodeDecodeError, ValueError, RecursionError) as e:
            raise PromotionRefused([*why, f"promotion request unreadable: {e}"]) from e
        if not isinstance(req, dict):
            raise PromotionRefused([*why, "promotion request is not a JSON object"])
        req_digest = "sha256:" + hashlib.sha256(req_bytes).hexdigest()
        if set(req) != REQUEST_KEYS or req.get("schema") != REQUEST_SCHEMA:
            why.append("promotion request does not follow neuralsurgeon.promotion-request/v1")
        elif canonical(req) != req_bytes:
            why.append("promotion request is not in canonical form")
        expect = {
            "alias": alias,
            "candidate_id": candidate_id,
            "candidate_digest": cand.digest,
            "decision_digest": decision.get("decision_digest"),
            "policy_digest": policy_digest,
        }
        for k, v in expect.items():
            if req.get(k) != v:
                why.append(f"promotion request {k} does not match ({req.get(k)!r})")
        if not DIGEST.match(str(req.get("decision_digest", ""))):
            why.append("promotion request decision_digest is not a sha256 digest")
        raw = req.get("approver")
        approver = person(raw)
        if approver is None or automatic(approver):
            why.append("approval cannot be automatic or anonymous, or hold invisible or control characters")
            raw = ""
        elif approver == person(cand.producer):
            why.append("the producer of a candidate cannot approve it")
        exp, issued_at = _ts(req.get("expires_at")), _ts(req.get("requested_at"))
        if exp is None or issued_at is None:
            why.append("promotion request has no valid requested_at/expires_at")
        else:
            if exp <= now:
                why.append("promotion request expired")
            if exp - issued_at > anchors.max_request_lifetime_s:
                why.append("promotion request lifetime exceeds the allowed maximum")
            if issued_at > now + 300:
                why.append("promotion request is dated in the future")
        if not isinstance(req.get("reason"), str) or not req["reason"].strip():
            why.append("promotion request gives no reason")
        if not isinstance(req.get("nonce"), str) or not req["nonce"].strip():
            why.append("promotion request has no nonce")
        if used_requests is not None and req_digest in used_requests():
            why.append("this promotion request was already used")
        key = anchors.approvers.get(raw) if raw else None
        if key is None:
            why.append(f"approver {raw!r} is not a trusted approver")
        elif not verifier.verify_attestation(req_copy, att_copy, key, PURPOSE):
            why.append(f"approval signature does not verify for {raw!r} (purpose {PURPOSE})")
        else:
            checks.append(f"approval signed by {raw}")

    if why:
        raise PromotionRefused(why)
    describe = getattr(verifier, "describe", None)
    return _issue(
        alias=alias,
        candidate_id=candidate_id,
        candidate_digest=cand.digest,
        decision_digest=str(decision.get("decision_digest")),
        policy_digest=str(policy_digest),
        approver=str(raw),
        reason=str(req.get("reason")),
        request_digest=req_digest,
        evidence_binding_digest=eb_digest,
        checks=tuple(checks),
        expires_at=float(exp),  # type: ignore[arg-type]
        registry=str(registry.root.resolve()),
        checked_at=float(now),
        trust={
            "keyring_digest": _digest(anchors.keyring),
            "approver_key_digest": _digest(key),
            "revoked_digest": _digest(anchors.revoked),
            "approved_policies": sorted(anchors.approved_policies),
            "verifier": describe() if callable(describe) else type(verifier).__name__,
        },
    )
