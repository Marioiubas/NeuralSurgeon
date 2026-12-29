# Noetform interface notes (proposals for coordination)

Status: **proposals only.** Nothing in this file has been sent to, pushed to or accepted
by another project. Each item is for that project's owner to accept, change or reject.

| Project | Revision inspected (read only) |
|---|---|
| CodeProof | main `6682300` (0.34.0) |
| ComputeMesh | rc/1.3 `e9a6df3` |
| IntelligenceOS | `cc06e28` |
| noetform-assurance | `6b05dfb` |

**Second inspection, 2026-12-22 (read only, for the Business Lab design):**

| Project | Revision inspected |
|---|---|
| CodeProof | main `72ccb3e` (1.0.0-rc.3) |
| ComputeMesh | `95f7339` (1.3.0) |
| IntelligenceOS | `d6717c7` |
| Sandbox | main `f489c66` |
| Chronos | `0e9bfe9` (development branch) |
| AegisQ | main `bb412bc`; `dev/2.x` `02a6e60` |
| Constellation | main `e17169a` |

The proposals in the CodeProof, ComputeMesh and IntelligenceOS sections were written against
the first table and were not re-checked against the newer revisions. One is out of date:
since ComputeMesh 1.3.0, `cmesh wait` exits 2 for a job a user cancelled (item 4 there).
The results of the second inspection are in
[`business_lab/ARCHITECTURE.md`](business_lab/ARCHITECTURE.md), section 9. The first
inspection did not cover AegisQ, Sandbox, Chronos or Constellation.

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

## AegisQ / Sandbox (written before inspection)

- **Intended use:** data-eligibility obligations per data part before training. Isolated
  execution comes only through ComputeMesh `--isolation broker`, whose policy digest is
  already bound into the workload id.
- **Gates:** integration waits for the human security gates (P0a, P0b, G-SEC, G-CRYPTO).
  NeuralSurgeon does not bypass or simulate them.

## Chronos / Constellation (written before inspection)

- **Chronos:** a possible consumer of Recovery Lab traces for system-level what-if
  simulation.
- **Constellation:** hardware-aware placement, later.
- No claims are made about memory pooling or heterogeneous acceleration.

## Business Lab (interfaces proposed 2026-12-22, the first two built)

Nothing here has been sent to or accepted by another project.

1. **CodeProof:** the lab exports traces and contracts for `eval agent` (B3, 2026-12-23). Version
   1.0.0-rc.5, commit `17f3220`, reads them as they are, also with attack categories (B4). No change is requested.
2. **IntelligenceOS:** the lab exports envelope v1 with `kind: business_simulation` and
   `status: info` (B4, 2026-12-23). The program reads it as it is and does not count it as a verdict. Request: simulation evidence should never make a model eligible to serve.
3. **ComputeMesh:** episodes as jobs, in phase B6. A killed worker must not cause a duplicate
   business effect; the lab's engine is responsible for that. Tested 2026-12-25 against 1.5.0 (`ab0993a`) on one machine: no duplicate
   ([`B6_RESULTS.md`](business_lab/B6_RESULTS.md)). Observation: a failed task is given out again at once, so ten attempts can be over
   within a database outage of 0.2 s. The lab waits on its own side. No change is requested.
4. **Sandbox:** the lab's tools as a pinned stdio MCP server, in phase B6. Tested 2026-12-25 against `bcc877a`: same
   logs as without it, all registered refusals hold. A script approved the server, in a throwaway account. A server inside it reaches HTTPS only, so it cannot use the lab's PostgreSQL.
5. **Chronos:** fault schedules exchanged as files, in phase B6. No business logic in Chronos. Tested 2026-12-25: the
   lab draws the schedules and Chronos runs them on its model of ComputeMesh, which is of 1.3.0.
6. **AegisQ:** its experimental data-policy engine is not part of B6. It stays a later candidate, as evidence only
   until its human reviews pass.
7. **Constellation:** no use yet.
