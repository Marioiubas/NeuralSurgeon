# Noetform interface notes (proposals for coordination)

Status: **proposals only.** Nothing in this file has been sent to, pushed to or accepted
by another project. Each item is for that project's owner to accept, change or reject.

| Project | Revision inspected (read only) |
|---|---|
| CodeProof | main `6682300` (0.34.0) |
| ComputeMesh | rc/1.3 `e9a6df3` |
| IntelligenceOS | `cc06e28` |
| noetform-assurance | `6b05dfb` |

**Not inspected in this phase:** AegisQ gateway, Sandbox, Chronos, Constellation. Nothing
below asserts how those behave.

NeuralSurgeon introduced no schema that conflicts with an existing one in the inspected
revisions. All new schemas are in the `neuralsurgeon.*` namespace
(`INTERVENTION_ARTIFACT_SCHEMA.md`).

## CodeProof

What NeuralSurgeon relies on today:

- `eval model --model-file` (subject digest = sha256 of the file);
- `seal`;
- `gate` with `--policy-digest`, `--keyring`, `--evidence-key`, `--sign-key`;
- `check-decision --keyring [--revoked]` (exit 0 = intact signed ACCEPT);
- `attest sign|verify --purpose`.

Proposals:

1. **Sign the signer name in attestations.** Today the signed message covers schema,
   purpose, file digest and `signed_at`, but not `signer`. NeuralSurgeon works around this
   by mapping each approver name to one key. Signing the name would let a verifier rely on
   it directly.
2. **Document the evidence digest rule.** The gate records a report's digest as the sha256
   of its canonical JSON (sorted keys, compact, seal included). This differs from the seal
   digest, which uses original key order with the seal removed. NeuralSurgeon reproduces
   the rule in `promotion.report_digest`. A documented rule, or a
   `codeproof digest --report`, would remove the duplication.
3. **Subject-scoped approvals.** A gate rule of the form "approval required for subject
   digest X under policy P" would let the human promotion approval live inside the signed
   decision, instead of in a second attestation.
4. **A pinned release for Noetform consumers.** The tests here used a local build of main.

## ComputeMesh (`computemesh.cli/v1`)

What NeuralSurgeon relies on today:

- one JSON document per command, with `--json`;
- the `request_id` idempotency of rc/1.3 §6.4, which does not compare specs;
- `finished && durable`;
- outputs collected only on exit 0.

Proposals:

1. **Collect artifacts on failure.** This could be opt-in, for example
   `--collect-on-failure PATTERN`. Recovery Lab needs the logs and snapshots of failed
   runs, which today are dropped.
2. **`fetch --json`.** Today `fetch` is the only command without a machine-readable
   result.
3. **Optional spec check on duplicate `request_id`.** Return an error when a repeated id
   arrives with a different spec digest. NeuralSurgeon already derives ids from a full
   workload digest, so this is defence in depth for other clients.
4. **`cmesh wait` exit code.** Make a user-cancelled job exit non-zero, or document that
   it exits 0. NeuralSurgeon treats only `succeeded` + `durable` + every task succeeded as
   a result.

## IntelligenceOS

Today `src/adapters/neuralsurgeon.rs` ingests training-run diagnostics
(`format_version`, `findings`). It has no notion of a candidate intervention.

Proposals:

1. **Consume intervention manifests as candidates.** Consume
   `neuralsurgeon.intervention/v1` manifests plus their CodeProof decision and evidence
   binding.
2. **IntelligenceOS is the deployment authority.** It holds deployment state, replay
   protection for promotion requests, authorization and rollback. NeuralSurgeon's local
   `Deployments` stays a research tool.
3. **Accept the planner output as advice, not as a decision.** The planner outputs
   eligibility reasons, a lifecycle cost breakdown, and a possible `None` recommendation.

## noetform-assurance

- No pins, keys, signatures, policies or verdicts were modified.
- When Phase 0 is ready for review, the owner may open a review. Its evidence should be:
  - the reproduction output;
  - the regression test files;
  - a test run by the reviewer, not the implementer's self-test.
- Self-test results in this repository are labelled as such and are not filed as evidence.

## AegisQ / Sandbox (not inspected)

- **Intended use:** data-eligibility obligations per data part before training. Isolated
  execution comes only through ComputeMesh `--isolation broker`, whose policy digest is
  already bound into the workload id.
- **Gates:** integration waits for the human security gates (P0a, P0b, G-SEC, G-CRYPTO).
  NeuralSurgeon does not bypass or simulate them.

## Chronos / Constellation (not inspected)

- **Chronos:** a possible consumer of Recovery Lab traces for system-level what-if
  simulation.
- **Constellation:** hardware-aware placement, later.
- No claims are made about memory pooling or heterogeneous acceleration.
