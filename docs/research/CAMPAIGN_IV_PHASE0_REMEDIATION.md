# Campaign IV Phase 0 — source-finding remediation and regression report

| | |
|---|---|
| Status | **Implemented** on branch `claude/friendly-thompson-co74i6`, commits `54531e9` (NS-01…NS-05) and `74acf98` (NS-06 infrastructure) |
| Independent review | **Not yet reviewed.** This report is the implementer's account. |
| Old code | `6f4e202`, the Campaign III merge |
| Reproduction | `experiments/campaign4/phase0/repro_findings_6f4e202.py`; output in `benchmarks/open_models/campaign4/phase0/repro_6f4e202.json` |
| Regression tests | `tests/test_personalize_phase0.py` (21 test functions, several parametrized) and `tests/test_personalize_raters.py` (11 tests) |
| Suite at `74acf98` | 276 passed, 4 skipped (lightning and MPS, environment-only). ruff clean. mypy clean apart from 4 pre-existing environment-only unused-ignore warnings in `recorder.py`. |

## Summary of findings

| ID | Finding (old behaviour, reproduced) | Fix | Key regression tests |
|---|---|---|---|
| NS-01 | Candidate identity was incomplete. The Campaign III winning manifest listed only `catalog`, the same artifacts as the LoRA-only candidate. The adapter was not identified at all. | `identity.py`: the `neuralsurgeon.intervention/v1` schema.<br>Required artifacts per operation kind; base model, tokenizer and runtime digests; generation settings; producer and data classes.<br>Strict, canonical bytes; the digest is the identity.<br>The registry re-verifies every artifact on store and on read. | `test_ns01_*`. These include the real Campaign III manifest, which is refused as legacy. |
| NS-02 | Promotion accepted an unsigned dict from the caller. The approver was free text (`"anyone at all"` was accepted). | `promotion.py`. `Deployments.promote` accepts only a `VerifiedPromotion`, which only `verify_promotion` can construct. That check requires:<br>(1) a CodeProof decision that passes `check-decision --keyring`, with outcome ACCEPT, signed, with exactly one subject equal to the candidate digest, an approved policy digest, signed evidence, and a fresh timestamp;<br>(2) a promotion request in canonical form, bound to alias, candidate, decision and policy, with expiry, nonce and a reason;<br>(3) a CodeProof attestation of that request by a trusted human approver who is not the producer and is not an automatic identity;<br>(4) a request that has not been used before. | `test_ns02_*`, plus `test_real_codeproof_signed_chain_promotes_and_forgeries_do_not`, which uses the real binary: producer key, wrong purpose, unsigned and forged decisions are all refused. |
| NS-03 | The planner recommended candidates that failed the requirement: a 0.5 rate against a minimum of 0.9, and a hybrid containing personal data. | `planner.py`. The rate is read only from a report bound into the signed decision. Eligibility uses the **lower** confidence bound, a minimum n and a confidence level. Hybrids carry the restrictions of every operation. Legacy candidates are ineligible. "No recommendation" is a valid answer. | `test_ns03_*` |
| NS-04 | The ComputeMesh request id ignored data contents, timeout, memory, environment and attempts, so a changed job reused an old result. | `computemesh.py`. The `neuralsurgeon.workload/v1` manifest binds input content digests (symlinks refused), collect patterns, resources, isolation and broker policy, timeout, attempts, environment and candidate identity. The request id is derived from its digest. Strict `computemesh.cli/v1` parsing. Results count only when the job is durable and fully successful. Secret-named environment variables are refused. | `test_ns04_*` |
| NS-05 | Lifecycle cost ignored storage; NaN and negative costs were accepted (the total was `nan`). | `planner.lifecycle_cost` adds training, search, evaluation, storage, inference and correction terms. Every term must be present, finite and non-negative, or the candidate is ineligible. | `test_ns05_*` |
| NS-06 | Semantic scores were relied on without an independently validated rater. Example: the Campaign III support rubric, κ 0.14 out of sample. | `raters.py`. Semantic metrics are `null` plus a status unless the rater is validated against attested, two-human, adjudicated labels. Validation needs an inter-human κ lower bound ≥ 0.60 first, then a rater κ lower bound ≥ 0.60, on ≥ 100 held-out items. Deterministic metrics are kept separate. | `tests/test_personalize_raters.py`, including a real `human-labels` attestation test |

## What the fixes do not do (residual risk)

1. **ComputeMesh.** The adapter was checked against the rc/1.3 (`e9a6df3`) CLI source and
   unit-tested with recorded documents. It has **not** been run against a live
   coordinator.
2. **CodeProof.**
   - The tests use a CodeProof 0.34.0 that was built locally from main (`6682300`), not a
     released and pinned binary.
   - The attestation's signer name is not part of the signed message. Trust therefore
     rests on the key: `TrustAnchors.approvers` maps each approver name to exactly one
     public key, and the attestation is verified against that key. This is reported
     upstream as a proposal in `NOETFORM_INTERFACE_NOTES.md`.
3. **Replay across hosts.** Replay protection is local: `Deployments.used_requests()`
   reads the local log. Two registries on different hosts could each accept the same
   request once. IntelligenceOS should own the authoritative replay check, because it
   owns deployment.
4. **Trust anchors.** The approver keys, keyring and approved policies are configuration
   supplied by whoever runs `verify_promotion`. Making that configuration authoritative is
   a governance task: noetform-assurance pins. This agent does not do it.
5. **Campaign III records are not grandfathered.** Their decisions are unsigned and their
   policy is unpinned, so under the new contract they can never be promoted. This is
   deliberate.
6. **Phase 1 cannot finish yet.** No human labels exist, so every semantic metric is null
   until people label data.
7. **Adversarial testing** is limited to the cases in the test files. No external
   red-team review has been done.

## How to reproduce

Old code, which shows the defects (run from the repository root on this branch):

```bash
mkdir -p /tmp/ns-6f4e202 && git archive 6f4e202 neuralsurgeon | tar -x -C /tmp/ns-6f4e202
```

```bash
PYTHONPATH=/tmp/ns-6f4e202 python experiments/campaign4/phase0/repro_findings_6f4e202.py
```

Fixed code:

```bash
CODEPROOF_BIN=/path/to/codeproof python -m pytest -q tests/test_personalize_phase0.py tests/test_personalize_raters.py
```

The real-CodeProof tests skip themselves when `codeproof` (≥ 0.33) or `openssl` is
missing. A skipped run is not evidence that the signed chain works.
