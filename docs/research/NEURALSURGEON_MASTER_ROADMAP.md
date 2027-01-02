# NeuralSurgeon (Forma) master roadmap

Status of this document: **proposed**. It sets direction. It is not a commitment, a
release plan or an acceptance record. Acceptance belongs to the owner, through the
independent review process in `noetform-assurance`.

Every status label in this document means one thing:

| Label | Meaning |
|---|---|
| implemented | code and tests exist on a branch |
| executed | an experiment ran and its raw outputs are committed |
| experimental | usable for research; no stability or security promise |
| proposed | designed, not built |
| independently accepted | an independent reviewer's evidence plus the owner's verdict; **nothing here has this status** |
| production-ready | not used for anything in this document |

## Direction

NeuralSurgeon becomes an **evidence-driven model adaptation, diagnosis, optimization and
recovery engine**. Direct weight surgery stays a research program, not the product.

The product question for a business requirement is:

> Which intervention meets the requirement most reliably and economically, and what is the
> evidence?

The answer may be a better prompt, retrieval, a deterministic parser, a LoRA adapter, a
smaller model, or nothing. An intervention is never chosen because it is a neural
intervention.

### What the measurements so far support (Campaign III, executed)

| Finding | Evidence | Limits |
|---|---|---|
| Activation steering did not beat an optimized prompt. On 1.5B every steering arm was significantly worse (prompt 0.80). On fresh 0.5B tickets, with exact string checks only, the optimized prompt beat steering (0.64 vs 0.28 short replies with the required facts); the probe gate left 40/40 off-task replies identical. | `docs/research/CAMPAIGN_III_RESULTS.md` WS3 and replication; Campaign IV WS5d (A10) | The support rubric failed out-of-sample validation (κ 0.14), so WS3 claims are negative or null only. WS5d measures string properties, not reply quality; one 0.5B model, synthetic tickets. |
| Sequential ROME and MEMIT decay with edit count. At N = 25, efficacy was 0.32 and 0.28. Adding edits 26–50 erases more of the first 25 for both ROME arms; a locality covariance reduces but does not prevent this. | WS4; Campaign IV WS5c (A9) | 0.5B model, synthetic facts. MEMIT 25 → 50 not distinguished (already near floor). Gated memory recalls more at N = 50 (0.69 vs 0.32) but does not isolate tenants. |
| Gated neural memory reached 1.0 edit efficacy, but changed the other tenant's answers. | WS4; re-measured in Campaign IV WS5 and WS5b | A similarity gate is not an authorization boundary. Calibrated and mean-centered gates improve this but still fail the isolation bar, also when calibrated at deployment size on fresh facts (WS5b); per-tenant banks are required. |
| LoRA + retrieval extracted all fields correctly on 60/60 synthetic e-mails. | WS5 extraction | Synthetic and small. **All 22 test SKUs also appear in the training set** (verified for this roadmap: `campaign3/data.py` cycles the 24-item catalog through training). The result cannot separate a learned skill from a memorized catalog. |
| Retrieval kept facts updatable; LoRA on facts hurt world knowledge. | WS5 facts | 0.5B; synthetic facts. |

A reviewer re-scored all 300 saved extraction predictions and matched every count. That
re-scored the saved outputs; it did not reproduce the inference.

## Architecture: six internal subsystems

These are modules inside one repository, not new products.

| Subsystem | Purpose | Today | Status |
|---|---|---|---|
| **Forma Adapt** | prompting, retrieval, LoRA/QLoRA, distillation for business skills | `neuralsurgeon.tune` (LoRA, datasets, adapters, memcheck) | implemented (LoRA); QLoRA, distillation proposed |
| **Forma Diagnose** | training-failure detectors, run analysis | `neuralsurgeon` detectors, zoo, UI, MCP | implemented |
| **Forma Intervene** | reversible neural and optimizer interventions | surgery over MCP; steering, ROME/MEMIT/gated memory in `experiments/` | experimental |
| **Forma Optimize** | model size, quantization and execution choice by lifecycle cost | `personalize.planner` | experimental; WS3 (A4) executed: 0.5B+adapter matched 1.5B+prompt (not distinguished) at 4.5× lower per-query cost, and torch.ao int8 dynamic quantization failed (0/180); WS3b (A6): torchao int8 matched fp32, bf16 matched at 2.4–3.1× speed; WS3c (A11): a 1.5B adapter reached 164/180 (beats the 0.5B adapter narrowly, not distinguished from the prompted 1.5B); with a fixed reference, the choice depends on the accuracy bar: 0.5B adapter bf16 at a 0.80 floor, 1.5B adapter bf16 at 0.90. The project owner set the 0.90 floor (2026-12-21), so the 1.5B adapter in bf16 is the configuration of record; it cleared the bar on its point estimate only (0.911, CI 0.86–0.95). WS3d (A12): on 600 fresh items it scored 0.80 (CI 0.77–0.83), **below the 0.90 floor**, and no tested configuration meets 0.90 (exploratory: most misses follow retrieval failures). WS3e (A13): a plural-normalizing retriever lifts the same model to 0.997 (CI 0.988–0.999) on new items, confirmed above 0.90; it mirrors the generator's plural rule, so real-world robustness is untested. Reported to the owner as a candidate change, not applied. WS3f (A14): on noisy synthetic mentions the plural fix scored 0.57 and a character-trigram retriever 0.885 (synonyms fail); nothing meets 0.90 on messy text. WS3g (A15): with independent English and Greek synonyms, trigrams + catalog aliases is best at 0.695 (English 0.88, Greek 0.42); embeddings, hybrid and reranking do not beat it; all arms silently guess on ambiguous requests. WS3h (A16): none of seven ask-back methods asks on ≥ 0.90 of unclear and ≤ 0.10 of clear requests. WS3i (A17): with the correct catalog row alone the model reaches 0.785 (English 360/360, Greek 111/240, limited by the action field), so retrieval alone cannot reach 0.90 there. WS3k (A20): a corrected ask-back rule improves on WS3h's but still misses the criterion (0.78 of unclear, 0.15 of clear asked), mainly on unfamiliar ways of excluding a product; promotion still needs the human gate |
| **Forma Evaluate** | effectiveness, regression, interference, evaluator validity | `personalize.raters`, `personalize.codeproof` | experimental |
| **Forma Registry** | immutable, complete candidate identities; promotion; rollback | `personalize.identity`, `registry`, `promotion` | experimental |

Hard rules for every subsystem:

- **Business facts stay outside weights.** Facts, catalogs, prices and policies live in
  versioned retrieval stores. Adapters learn procedures.
- **Tenant isolation lives outside the network.** No similarity threshold is an access
  control.
- **No automatic promotion.** In Noetform, IntelligenceOS owns deployment state,
  authorization and rollback. NeuralSurgeon supplies candidates, manifests and evidence.
- **No metric is reported from an unvalidated rater.** An unvalidated metric is `null`
  plus a status, never zero.

## Milestones

| Milestone | Objective | Exit evidence | Status |
|---|---|---|---|
| **P0** | Fix candidate identity, promotion and planner correctness (NS-01…NS-05) | Reproduction on `6f4e202` and regression tests (`CAMPAIGN_IV_PHASE0_REMEDIATION.md`) | implemented; awaiting independent review |
| **P1** | Trustworthy evaluation (NS-06) | Human-labelled, attested, two-rater, adjudicated set per dimension; inter-human and rater κ lower bound ≥ 0.60 on ≥ 100 held-out items | infrastructure implemented (`raters.py`); **human labelling not started: it needs people** |
| **P2** | Experimental skill-adaptation pipeline | Campaign IV WS2 on disjoint businesses | executed once on 0.5B (Campaign IV WS2): skill transfer **not** demonstrated under the pre-registered rule; see `CAMPAIGN_IV_RESULTS.md` |
| **P3** | Distributed experiments through ComputeMesh | Seeds and shards as independent jobs via `computemesh.cli/v1`; resumable | adapter implemented; **not run against a live coordinator** |
| **P4** | Forma Recovery Lab | Controlled anomalies; counterfactual recovery vs conventional baselines | executed (A3, A5): only `reinit_dead` on dead units is supported (10/10, beats removal alone); the lr_spike claim did not replicate; for corrupted inputs a plain lr cut (9/10) beat surgery (4/10); rollback 10/10 at 7% extra compute |
| **P5** | Cross-business generalization | WS2 at ≥ 3 businesses × ≥ 3 seeds | proposed |
| **P6** | Data-policy and isolation controls | AegisQ obligations and Sandbox broker, once their human security reviews pass | proposed; blocked on AegisQ P0a/P0b, G-SEC, G-CRYPTO |
| **Business Lab** | Simulated company with persistent state, to compare systems on complete business tasks | [`business_lab/ROADMAP.md`](business_lab/ROADMAP.md), phases B1 to B8 | B1 (Rust engine, PostgreSQL, scripted company, evaluator) executed: self-test BL-0 met, no model involved, not independently accepted ([`BL0_RESULTS.md`](business_lab/BL0_RESULTS.md)); B2 (model customers) executed: no model good enough by AI review ([`BL1_RESULTS.md`](business_lab/BL1_RESULTS.md)); B3 (support employee on tools, scripted customers) executed: criteria met as a self-test, the 1.5B model gets 14 of 36 right in a fixed workflow and 0 with free tool use ([`B3_RESULTS.md`](business_lab/B3_RESULTS.md)); B4 (crashes, attacks, hidden seed, exports) executed: criteria met as a self-test, 0 duplicates in 1,380 crash cases, 0 unauthorized effects in 1,000 attacks, permitted unwanted commands not stopped ([`B4_RESULTS.md`](business_lab/B4_RESULTS.md)); B4b (customer confirms reorders, parcels need the carrier's event, no repeats) executed: criteria met as a self-test, 0 unauthorized effects in 1,520 attacks, four permitted kinds stay open ([`B4B_RESULTS.md`](business_lab/B4B_RESULTS.md)); B5 part 1 (readers, guard, retrieval, workflow, scripted customers) executed as a self-test: guard and 4B reader help, retrieved text hurts, adapter and workflow against free tool use not distinguished ([`B5_RESULTS.md`](business_lab/B5_RESULTS.md)); BL-3 (the same tickets in another shop, scripted customers) executed as a self-test: 4B reader held, guard and larger model help again, the adapter gets worse and falls behind the plain prompt ([`BL3_RESULTS.md`](business_lab/BL3_RESULTS.md)); BL-3b executed as a self-test: that fall came from an example in the prompt that did not fit the shop; with a fitting one or none the adapter recovers but is not ahead of the plain prompt ([`BL3B_RESULTS.md`](business_lab/BL3B_RESULTS.md)); BL-2 blocked; B6 (scripted episodes as ComputeMesh jobs, real failures, tools in Sandbox, one machine) executed as a self-test: 0 duplicates in 470 takeovers, all 4,200 tickets right ([`B6_RESULTS.md`](business_lab/B6_RESULTS.md)); B6b (models as workers that start again, one machine) executed as a self-test: restarted after an effect, the 4B repeated it in 20 of 34 chosen tickets, with a notebook of its answers in none; on the cluster no failure came after an effect ([`B6B_RESULTS.md`](business_lab/B6B_RESULTS.md)); B7 and B8 proposed; synthetic by definition, so it does not replace A19 (real e-mails) or change any gate |
| Research | Steering, neural memories, weight surgery | Campaign IV WS5, WS5b, WS5c, WS5d | gated-memory isolation executed (A7) and re-tested on fresh facts with deployment-size calibration (A8): small-bank calibration over-states isolation; no gate isolates tenants at a usable τ (isolation only at τ 0.975, where tenant-A held-out falls to 0.18); only per-tenant routing isolates. Weight-edit scaling to N = 50 executed (A9): interference grows for ROME; the locality covariance helps but does not prevent it. Steering re-tested on fresh tickets with exact checks (A10): the optimized prompt beats steering; the probe gate is exactly local (40/40). |
| **Weight-space programming (WSP)** | Can a programmer, above all a language model, read, write or repair weights by reasoning, without gradient descent? | [`WEIGHT_SPACE_PROGRAMMING_WORKSTREAM.md`](WEIGHT_SPACE_PROGRAMMING_WORKSTREAM.md) | WSP-0 (ordinary program, small known circuits, no language model) executed as a self-test: 6 of 8 criteria met, 2 of 27 possible repairs refused ([`WSP0_RESULTS.md`](wsp/WSP0_RESULTS.md)); strict patch executor implemented, not independently reviewed; WSP-1 (does a model read the network or its outer layers) executed once with one Claude model: 4 of 4 criteria met, 40 of 48 small constructed networks read right, 8 out of tokens, none wrong; a plain program gets 48 of 48 ([`WSP1_RESULTS.md`](wsp/WSP1_RESULTS.md)); WSP-2 (does a model write a right change) executed once: 29 of 36 right, 7 out of tokens, none wrong, 4 of 5 criteria met, not the one on reliability; an ordinary search gets 34 of 36 ([`WSP2_RESULTS.md`](wsp/WSP2_RESULTS.md)); WSP-3 (find hidden faults, leave healthy networks alone, refuse the impossible) executed once: 72 of 72 right, 5 of 6 criteria met, the one on test results undecided; ordinary code does the same completely ([`WSP3_RESULTS.md`](wsp/WSP3_RESULTS.md)); WSP-4 (facts in a real model without a gradient search) executed once: 2 of 6 criteria met, the primary one not (0.545 right on new wordings against 0.495 for ROME, p = 0.19; a prompt with the facts 0.86), so the line of editing real models ends ([`WSP4_RESULTS.md`](wsp/WSP4_RESULTS.md)); **closed on 2026-12-27**, later steps not started; changes no gate and no configuration |
| **Capability compilation (NCC)** | Can a program decide which parts of a business task need a model, so that a small model with code beats a larger one acting freely? | [`CAPABILITY_COMPILATION_WORKSTREAM.md`](CAPABILITY_COMPILATION_WORKSTREAM.md) | **closed without an answer.** The compiler failed in one piece, in two attempts ([results](../../experiments/capability_compilation/PILOT_RESULTS.md)), and in small steps ([results](../../experiments/capability_compilation/STEPS_RESULTS.md)): rules became a program at once, reading three languages did not fit its limits. No third design, as registered. Checked first: the lab's scripted customers need no model at all (429 of 440 right with nine search patterns) |
| **Neural recovery (ANR)** | Can a system choose the response to a failed training run better than going back to a checkpoint? | [`NEURAL_RECOVERY_PROGRAM.md`](NEURAL_RECOVERY_PROGRAM.md) | ANR-1 done: no single response fits all five faults ([results](../../experiments/neural_recovery/ANR1_RESULTS.md)); ANR-2 done: chooses well on unseen faults, but only 43 steps better than a simple habit (needed: 100), so the line ends ([results](../../experiments/neural_recovery/ANR2_RESULTS.md)); from it CKP-1 (three rules hold in a small world, [results](../../experiments/checkpoint_check/CKP1_RESULTS.md)) and CKP-2 (no better than the snapshot with the lowest held-out loss, so no function, [results](../../experiments/checkpoint_check/CKP2_RESULTS.md)); continued P4 |

### Order from 2026-12-27

1. WSP closed. 2. Chronos repairs, merged. 3. B6c, done ([results](business_lab/B6C_RESULTS.md)). 4. NCC, closed: its compiler failed in one piece ([results](../../experiments/capability_compilation/PILOT_RESULTS.md)) and in small steps ([results](../../experiments/capability_compilation/STEPS_RESULTS.md)), no answer. 5. ANR-1, done ([results](../../experiments/neural_recovery/ANR1_RESULTS.md)); ANR-2, done, bar not reached ([results](../../experiments/neural_recovery/ANR2_RESULTS.md)); from it, as a separate question, CKP-1: which checkpoint is still clean? done, all three rules hold in a small invented world ([results](../../experiments/checkpoint_check/CKP1_RESULTS.md)); CKP-2, an experimental function with its own test, done: no better than going back to the snapshot with the lowest held-out loss, so no function ([results](../../experiments/checkpoint_check/CKP2_RESULTS.md)). 6. Connection to IntelligenceOS, once there is something worth connecting;
until then the interfaces in [`NOETFORM_INTERFACE_NOTES.md`](NOETFORM_INTERFACE_NOTES.md) are enough. The shares below are older than this order.

### Order from 2026-12-30

Most effort goes to the product: an independent security review of promotion and rollback, and a stable run format
and Python API ([`docs/STABILITY.md`](../STABILITY.md)). About a fifth goes to
[Track C](TRACK_C_ADVANCED_RESEARCH.md): five research questions, each with a small first study that needs the
owner's go-ahead before it is registered. **proposed**; nothing of it has run.

- Run format and Python API: **implemented** (format contract, golden run, API contract).
- Promotion and rollback review: **done by a separate AI session, not a person**
  ([PROMOTION_SECURITY_REVIEW.md](PROMOTION_SECURITY_REVIEW.md)). 17 findings, 4 high; the code-level ones are
  fixed and tested, the rest are known limits in the contract. A human review is still open.
- Track C: C2's structural part **passed** ([C2S results](../../experiments/track_c/C2S_RESULTS.md)): 40 of 40
  genuine interventions certified and accepted, 24 of 24 faults refused; a guarantee about which weights change, not
  about behaviour. C1, cheap against exact localization: **not passed**
  ([C1 results](../../experiments/track_c/C1_RESULTS.md)). Attribution patching shares 7.7–8.7 of the 10 strongest
  sites with exact patching at 0.5B, 1.5B and 4B, but found the planted edit in 5, 1 and 6 of 6 edits, and every
  size had to pass. Looped transformers: L3, the loop count in the structural certificate,
  **passed** ([L3 results](../../experiments/looped/L3_RESULTS.md)); L1 ran and is **invalid**, with no verdict: a generation fault in the vendored Ouro code at 2 or more loops ([L1 results](../../experiments/looped/L1_RESULTS.md)); L1b, on unseen facts with correct generation, ran and is valid: H1 fails, H2 breaks, H3 mixed ([L1b results](../../experiments/looped/L1B_RESULTS.md)); L2, attribution against exact patching per layer and loop, is registered ([L2](../../experiments/looped/L2_REGISTRATION.md)).

### Suggested effort allocation

| Area | Share |
|---|---|
| Skill adaptation (LoRA + retrieval) | 25% |
| Evaluation and CodeProof integration | 20% |
| Training diagnosis and recovery | 20% |
| ComputeMesh distributed experiments | 15% |
| Registry, privacy, deployment integrity | 10% |
| Advanced weight surgery and steering | 10% |

## Lifecycle cost

The planner ranks eligible candidates by the cost per accepted task at expected volume N:

```
C = training + search + evaluation + storage + N·inference + N·(1−q)·correction
cost_per_accepted = C / (N·q)
```

Here q is the accepted rate read from signed evidence; the lower confidence bound gives
the pessimistic cost. Every term must be measured, finite and non-negative. A missing term
makes the candidate ineligible; it is never treated as zero. Prices are stated assumptions
in every report.

## Noetform integration

Target architecture. **These connections are not yet operational.**

| Project | Role for Forma | State on 2026-12-20 |
|---|---|---|
| IntelligenceOS | Requirements, final deployment authority, Studio | Its NeuralSurgeon adapter ingests training-run diagnostics only (`src/adapters/neuralsurgeon.rs`). Candidate manifests and evidence: **proposed** (`NOETFORM_INTERFACE_NOTES.md`). |
| ComputeMesh | Experiments, seeds, shards, recovery | Adapter targets `computemesh.cli/v1` (rc/1.3). Failure-artifact collection does not exist upstream; requested. |
| CodeProof | Scoring, gates, signed decisions, attestations | Promotion uses `check-decision --keyring` and `attest` (0.33+). Tested against a locally built 0.34.0. |
| AegisQ | Data eligibility, per-part obligations | Not inspected in this phase. Experimental until its human security reviews pass. |
| Sandbox | Isolated execution, broker | Only through ComputeMesh `--isolation broker` (policy digest bound into the workload id). Sandbox repository not inspected. |
| Chronos | System-level simulation of recovery and scheduling | Not inspected; proposed. NeuralSurgeon keeps tensor-level replay. |
| Constellation | Hardware-aware placement | Not inspected; later. No claims of memory pooling or heterogeneous acceleration. |

## Long term

- **Forma Adaptation:** small, privately hosted models doing specialized business tasks,
  chosen and verified with evidence. This is the nearer commercial opportunity.
- **Forma Recovery Lab:** diagnose, replay and recover failed training runs through
  reversible, independently evaluated interventions. This is the larger technical and
  research opportunity.

Mechanistic methods contribute to both. The company does not depend on any one of them
working.
