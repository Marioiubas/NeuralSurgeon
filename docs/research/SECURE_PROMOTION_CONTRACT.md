# Secure promotion contract (Forma Registry)

Status: **implemented, experimental** (`neuralsurgeon/personalize/promotion.py`,
`registry.Deployments`). The implementer has **not** reviewed it as independent. It is
not a reviewer-controlled contract and does not change any noetform-assurance pin, key,
policy or verdict.

On 2026-12-30 a separate AI session of the same model family reviewed it and found 17
faults ([PROMOTION_SECURITY_REVIEW.md](PROMOTION_SECURITY_REVIEW.md)). The faults the code
can fix are fixed and tested; the others are listed under "Known limits" below. That review
is **not** a human review and not an independent acceptance: the contract is still
experimental, and no promotion should rely on it against a hostile producer until a person
has reviewed it and CodeProof's own handling of the inputs (below) is checked.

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
together. Malformed input of any kind (wrong JSON types, deep nesting, bytes that are not
UTF-8, a missing CodeProof) is a `PromotionRefused` too, never another error. The time used
(`now`) and the age limits must be finite numbers.

**Inputs are read once.** The decision, the request and the attestation are each read once
into a new folder only this process can read. CodeProof checks those copies, by absolute
path, and Python parses the same bytes. A file that changes during verification therefore
cannot show CodeProof one content and Python another, and a file named like an option
(`--help`) cannot reach CodeProof as an option. Each CodeProof check has 60 seconds; no
answer counts as a failure.

**Candidate**

- The registry re-reads the candidate:
  - canonical bytes;
  - id matches digest;
  - complete identity, with exact types (`do_sample` is true or false; `seed` and
    `max_new_tokens` are integers, not booleans);
  - every stored artifact verifies. Base weights and tokenizer are pinned by digest only:
    they are not stored, so they are not compared with files.
- The candidate name holds only letters, digits and `._+-` (at most 100, starting with a
  letter or digit), and a candidate id has the form `name@` plus 12 hex digits. Neither can
  name a file outside the registry.
- The id is a short label (48 bits of the digest): two candidates can be made to share one.
  Every check compares the full digest, never the id alone.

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
- It is declared by the caller and not signed: its digest is logged, but the dataset,
  references and predictions it names are not compared with the decision's signed evidence.

**Request**

- It is exactly `neuralsurgeon.promotion-request/v1`, in canonical form (the bytes
  `make_request` writes).
- Alias, candidate id and digest, decision digest and policy digest match this promotion.
- Names are compared after NFKC normalisation and case folding. A name with an invisible,
  control or line-separating character is refused.
- The approver is not automatic (`agent`, `bot`, `ci`, `claude`, `github-actions`, names
  starting with `agent` or ending in `-bot` or `[bot]`, and a few more) and is not the
  producer.
- `now < expires_at`; `requested_at` is at most 300 seconds ahead of `now` (clock skew);
  the lifetime is at most `max_request_lifetime_s` (default 7 days).
- A reason and a nonce are given (non-empty text).
- The request digest has not been used before.

**Approval**

- The approver is a key in `TrustAnchors.approvers`.
- `codeproof attest verify REQUEST --purpose forma-promotion --key <approver key>` succeeds.

**Result**

- On success, the result is a frozen `VerifiedPromotion`. `Deployments.promote` accepts
  only the very object `verify_promotion` returned in this process: a copy made with
  `dataclasses.replace`, and an unpickled one, are refused, and pickling or copying it
  raises.
- `Deployments.promote(alias, verified, now=None)` re-checks the alias, that the object was
  verified against this registry, and that the request has not expired at `now`. Under the
  lock it checks replay against the log again, re-reads the candidate and requires its
  digest to be the approved one. It then appends a record holding the candidate and its
  digest, the decision digest, the policy, the approver, the request digest, the checks
  performed, the time used, the expiry, and what was trusted (digests of the keyring, the
  approver's key and the revocation list, the approved policies, and which verifier ran).
- Withdrawn keys, approvers or policies are not re-checked by `promote`: verify and promote
  together.
- Reading the log, deciding and writing happen under a file lock (`deployments.lock`), so
  two promotions at the same time cannot use one request twice. On a file system without
  locks the promotion fails.
- `Deployments.deployed(alias)` returns the deployed identity after checking that its stored
  digest is the logged one. Use it, not `current(alias)` (an id), to load what is deployed.

**The log**

- Rows are written in ASCII, so text in a name or reason cannot split a row, and are split
  at `\n` only, so rows an older version wrote still read.
- A row counts once its newline is written. A row left unfinished by a crash or a full disk
  is not a row; the next change moves it to `deployments.jsonl.torn` and writes after it.
  A write that fails is cut back off; every write is flushed to disk.

**Rollback**

- Rollback undoes the promotion in force. Repeated rollbacks go back one promotion at a
  time, until nothing is deployed; one more is refused.
- Rollback re-verifies the previous candidate and compares it with the recorded digest.
  It is a local operation and does not replace IntelligenceOS rollback.
- **Rollback is not authenticated.** Anyone who can call it can roll back, and the approver
  is a name the caller gives. The row records `"authenticated": false`. Automatic or empty
  names and an empty reason are refused. An emergency rollback stays possible on purpose.
- The candidate it returns to is not re-checked against keys, approvers or policies withdrawn
  since it was deployed.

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

These were found or confirmed in the 2026-12-30 review and are not fixed in code.

- **The producer names itself.** "The approver is not the producer" compares the
  producer field the producer wrote with the approver's name. A producer that writes
  another name passes. Normalisation stops look-alike spellings, not a different name. Until
  producers are authenticated (a producer key, or producer names per approver in the trust
  anchors), an approver must not approve their own work under any name.
- **Who is human is the trust anchors' decision.** The list of automatic names catches the
  usual ones; an anchor that lists a process under a person's name is not detected.
- **The caller chooses the trust anchors, the verifier and the clock.** A caller who passes
  an old `now` makes old papers current again. The log now records which anchors and
  verifier were used and the time given, so a promotion made with other anchors or a fake verifier can be seen afterwards,
  not prevented. The deployment owner should create `TrustAnchors` and check the log.
- **A writer in the registry folder is not resisted.** Anyone who can write the registry can
  add, insert or delete log rows (a deleted log makes a used request valid again) and delete
  the lock file. Protect the folder (mode 0700) and keep the log where IntelligenceOS can
  check it. A hash chain with its head kept outside the folder would show cuts and deletion;
  it is not built.
- **A damaged predecessor blocks rollback.** If the candidate before the current one has a
  missing or altered artifact, rollback is refused and the current one stays. There is no
  "deploy nothing" step yet.
- **Any local reader of `deployments.lock` can hold it** and make promotion and rollback
  wait without limit.
- **CodeProof's own handling of the inputs was not tested by the review**: options, pipes,
  unknown fields, whether it parses JSON exactly as Python does. The fix above (private
  copies, absolute paths) does not depend on it.

- The approver name is not inside the CodeProof attestation's signed message. Binding a
  name to a key is done by the trust anchors. An upstream change is proposed.
- Two rollbacks at the same time count as two: they go back two promotions. A rollback does
  not say which promotion it means to undo.
- Replay protection is per registry. Across hosts it needs an authoritative log, which
  should be IntelligenceOS.
- Approving a candidate is an **approval to deploy a candidate**. It is not an assurance
  verdict, and it does not change any noetform-assurance record.
