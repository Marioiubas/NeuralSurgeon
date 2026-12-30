# Security review of promotion and rollback (2026-12-30)

Status: **review done, fixes implemented and tested; not independently accepted.**

## Who reviewed, and what that is worth

- The reviewer was a **separate AI session of the same model family** as the implementer.
  It was given the code, the contract and the tests, not the implementer's conclusions, and
  it worked in its own copy of commit `baf1c4b`.
- This is **not a human review** and not an independent acceptance. Reviewer and
  implementer can share blind spots. The contract stays *experimental*.
- The implementer (this session) then checked every finding against the code by running the
  reviewer's proof scripts, and wrote the fixes. A producer cannot approve its own work, so
  this page does not say the fixes are accepted. That needs a person.

The reviewer's report is kept unchanged in
[promotion_review_2026-12-30/REPORT.md](promotion_review_2026-12-30/REPORT.md), with its
proof scripts in `poc/`. `SHA256SUMS` pins every file. The scripts expect a checkout of the
reviewed commit at `../repo`.

## Scope

- Code: `neuralsurgeon/personalize/{promotion,registry,identity,codeproof}.py`, the file
  lock in `neuralsurgeon/store.py`, and, for comparison, `neuralsurgeon/tune/registry.py`.
- Documents: [SECURE_PROMOTION_CONTRACT.md](SECURE_PROMOTION_CONTRACT.md),
  [INTERVENTION_ARTIFACT_SCHEMA.md](INTERVENTION_ARTIFACT_SCHEMA.md), `SECURITY.md`.
- Attackers: a producer who controls the candidate, evidence and request files (T1); a script
  with only the public API (T2); a writer in the registry folder without keys (T3); a crash or
  concurrency (T4); the clock (T5).
- Not examined: Windows, network file systems, power loss, the planner, raters and
  ComputeMesh, and known vulnerabilities in dependencies.

## The real CodeProof

The reviewer had no CodeProof binary and used a separate stand-in that verifies real
Ed25519 signatures. Afterwards the implementer built the real tool (1.0.0-rc.13) from its
public source and checked the one question the stand-in could not answer:

```text
codeproof check-decision --help --keyring K         exit 0
codeproof attest verify --help                       exit 0
codeproof attest verify -h ... --attestation --help  exit 0
```

The real tool prints help and exits 0 when `--help` or `-h` stands where a file name goes.
**F2 is therefore a real high-severity fault** in the reviewed code. The new test
`test_f2_option_names_do_not_pass_the_real_codeproof` uses the real binary: on the reviewed
code, files named `--help`, `-h` and `--version` passed both signature checks with no real
signature; on the fixed code they are refused. The existing end-to-end test with the real
tool (signed chain promotes; forgeries, wrong key, wrong purpose and Campaign III decisions
are refused) passes on the fixed code. Until now it had been skipped because its version
check could not read `1.0.0-rc.13`, which has been corrected.

## Findings and what was done

The finding numbers are the reviewer's. **Fixed** means changed in code with a test that
fails on the reviewed code and passes now. **Limited** means part of it is fixed and the
rest is written down in the contract's "Known limits". **Documented** means no code change.

| # | Severity | Finding | Status |
|---|---|---|---|
| F1 | High | Decision and request read twice: the checked bytes are not the bytes used. An unapproved candidate was deployed | **Fixed.** Each input read once into a private folder; CodeProof checks the copies; Python parses the same bytes |
| F2 | High (confirmed with the real tool) | File names reach CodeProof as options and switch off both signature checks | **Fixed.** Private copies with fixed names, and every path passed absolute |
| F3 | High | A line-separator character in a name or reason makes the log unreadable for every alias | **Fixed.** Rows written in ASCII, split at `\n` only; such names refused |
| F4 | High | 48-bit id: approved and deployed candidate can differ; `promote` did not compare digests | **Limited.** `promote` compares the digest; `deployed(alias)` checks it when loading. The id stays 48 bits (changing it would change every id), and the contract says the digest is the identity |
| F5 | Medium | Candidate name used as a path: a manifest outside the registry | **Fixed.** Names `[A-Za-z0-9][A-Za-z0-9._+-]{0,99}`; ids must be `name@` + 12 hex digits |
| F6 | Medium | `dataclasses.replace` and pickle make a `VerifiedPromotion` without verification | **Fixed.** `promote` accepts only the very object issued in this process; pickling and copying raise |
| F7 | Medium | `promote` does not re-check expiry; the object works in another registry | **Limited.** Expiry and registry checked in `promote`. Withdrawn keys, approvers and policies are not re-checked there |
| F8 | Medium | "Approver is not the producer" compares text the producer writes | **Limited.** Names normalised (NFKC, case folding); invisible characters and more automatic names refused. The producer still names itself |
| F9 | Medium | Rollback takes any approver text and restores withdrawn candidates | **Limited.** Named person and reason required; rows record `"authenticated": false`. Rollback stays unauthenticated on purpose (emergencies) |
| F10 | Medium | Caller chooses anchors, verifier and clock; `now=nan` passed the time checks | **Limited.** A clock or age limit that is not a finite number is refused; the log records what was trusted and the time used. The caller still chooses |
| F11 | Medium | An interrupted append disables the log for every alias | **Fixed.** An unfinished last row is not a row and is moved to `deployments.jsonl.torn`; a failed write is undone; every write is flushed with `fsync` |
| F12 | Low | A writer in the registry folder can forge, cut or delete the log | **Documented.** Outside what the registry can resist; folder must be protected |
| F13 | Low | A damaged predecessor blocks every rollback | **Documented** |
| F14 | Low | Checks looser than stated (non-canonical request, empty nonce, `exp == now`, loose types, `$` before a newline) | **Fixed**, except the 300 s clock tolerance, now documented |
| F15 | Low | Malformed input raises other errors than `PromotionRefused`; no time limit on the tool | **Fixed** for promotion (always a refusal; 60 s per check). The planner's `measured_estimate` is unchanged and still raises on a report whose subject is text, as a Business Lab test records |
| F16 | Low | Evidence binding and base digests recorded but not verified | **Limited.** The check texts and the contract now say so; neither is verified |
| F17 | Info | Any local reader can hold the lock and block changes | **Documented** |

## Claims that held

The reviewer attacked these and they held. The proof scripts still find them holding on
the fixed code:

- single use of a request, also after rollback and with 8 processes at once;
- binding to alias and candidate;
- wrong key or purpose;
- forged, BLOCK and stale decisions;
- duplicate keys and NaN;
- the request lifetime limit;
- altered artifacts and manifests at promotion and rollback.

## Tests

- `tests/test_promotion_review.py`: 60 tests, one or more per finding F1–F16. On the reviewed
  code (with `promote(..., now=)` removed where the old signature lacked it), 54 fail for the
  reason the finding describes, the real-tool F2 test fails as well, and the other 5 pass on
  both: names used so far stay accepted, the identity round trip is unchanged, and three
  inputs the old code already refused.
- `tests/test_chronos_personalize.py` builds its promotions through the module's private
  issuing function rather than the private token. The same assertions run.
- The earlier promotion, rater and Business Lab tests pass unchanged.

## What this review does not cover

- A human review of the contract and the fixes. **Recommended before any promotion relies on
  this path against a producer who is not trusted.**
- CodeProof's own parsing (pipes, unknown fields, whether its JSON reading matches Python's),
  key roles and revocation inside the tool.
- Which CodeProof binary is run: it comes from `CODEPROOF_BIN` or `PATH`. Its path is now
  logged, its version and digest are not.
- Power loss, Windows, network file systems and case-insensitive file systems.

Nothing here promotes anything, changes a noetform-assurance pin, key, policy or verdict, or
counts as a human sign-off.
