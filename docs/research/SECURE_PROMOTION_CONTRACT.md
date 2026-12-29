# Secure promotion contract (Forma Registry)

Status: **implemented, experimental** (`neuralsurgeon/personalize/promotion.py`,
`registry.Deployments`). The implementer has **not** reviewed it as independent. It is
not a reviewer-controlled contract and does not change any noetform-assurance pin, key,
policy or verdict.

## Principles

1. **NeuralSurgeon does not own deployment.** In Noetform, IntelligenceOS owns
   deployment state, authorization and rollback. `Deployments` is local bookkeeping for
   research and offline use. It enforces the same checks so that it cannot be used as a
   shortcut around them.
2. **No automatic promotion.** Every promotion needs a fresh, signed approval from a named
   human. That human cannot be the candidate's producer. Automatic, agent and anonymous
   identities are refused.
3. **Evidence is signed and bound.** A promotion is based on a CodeProof decision that
   verifies against a keyring, is about exactly this candidate's digest, and was made under
   a policy the deployment owner has approved.
4. **Fail closed.** Any missing, stale, unverifiable or mismatched element refuses the
   promotion with `PromotionRefused(reasons)`. Nothing defaults to "allow".

## Who supplies what

| Input | Supplied by | Never supplied by |
|---|---|---|
| Candidate identity and artifacts | producer (training/intervention run) | — |
| Evidence (report, predictions) and CodeProof decision | evaluator, with the CodeProof `gate` | producer, as evaluator of its own candidate |
| `TrustAnchors`: keyring, approver public keys, approved policy digests, age limits, revocations | deployment owner (later: noetform-assurance pins) | producer; implementing agents |
| Promotion request + attestation | human approver | producer; any automatic identity |

## Verification (`verify_promotion`)

All of the following must hold. Each failure adds a reason, and all reasons are reported
together.

**Candidate**

- The registry re-reads the candidate:
  - canonical bytes;
  - id matches digest;
  - complete identity;
  - every artifact verifies.

**Decision (CodeProof)**

- `codeproof check-decision --keyring K [--revoked R]` exits 0: an intact, signed ACCEPT.
- The outcome is `accept` and there is a signature.
- There is exactly one subject, and its digest equals the candidate digest.
- The policy digest is in `approved_policies`.
- Every evidence item has `integrity: "signed"`.
- `decided_at` is not in the future and is not older than `max_evidence_age_s` (default
  30 days).

**Evidence binding** (if given)

- Its candidate digest and policy digest match the decision.
- The evaluator is not the producer.

**Request**

- It is exactly `neuralsurgeon.promotion-request/v1`.
- Alias, candidate id and digest, decision digest and policy digest match this promotion.
- The approver is not automatic and is not the producer.
- `requested_at ≤ now < expires_at`, and the lifetime is at most `max_request_lifetime_s`
  (default 7 days).
- A reason is given.
- The request digest has not been used before.

**Approval**

- The approver is a key in `TrustAnchors.approvers`.
- `codeproof attest verify REQUEST --purpose forma-promotion --key <approver key>` succeeds.

**Result**

- On success, the result is a frozen `VerifiedPromotion`, which only this function can
  construct.
- `Deployments.promote(alias, verified)` accepts nothing else. It re-checks the alias,
  checks replay against the log again, and re-reads the candidate. It then appends a
  record holding the candidate, the decision digest, the policy, the approver, the request
  digest and the checks performed. Reading the log, deciding and writing happen under a file
  lock (`deployments.lock`), so two promotions at the same time cannot use one request twice.
  On a file system without locks the promotion fails.

**Rollback**

- Rollback undoes the promotion in force. Repeated rollbacks go back one promotion at a
  time, until nothing is deployed; one more is refused.
- Rollback re-verifies the previous candidate and compares it with the recorded digest.
  It is a local operation and does not replace IntelligenceOS rollback.

## Exercised end to end

`tests/test_personalize_phase0.py::test_real_codeproof_signed_chain_promotes_and_forgeries_do_not`
uses the real CodeProof binary (0.34.0, built from main) and OpenSSL-generated Ed25519
keys.

- **Promotes:** the signed chain (`eval model` → `seal` → `gate` with a signed decision →
  human attestation).
- **Refused:**
  - an attestation signed with the producer's key;
  - an attestation made for the wrong purpose;
  - an unsigned decision;
  - a forged decision;
  - every Campaign III decision.

## Known limits

- The approver name is not inside the CodeProof attestation's signed message. Binding a
  name to a key is done by the trust anchors. An upstream change is proposed.
- Two rollbacks at the same time count as two: they go back two promotions. A rollback does
  not say which promotion it means to undo.
- Replay protection is per registry. Across hosts it needs an authoritative log, which
  should be IntelligenceOS.
- Approving a candidate is an **approval to deploy a candidate**. It is not an assurance
  verdict, and it does not change any noetform-assurance record.
