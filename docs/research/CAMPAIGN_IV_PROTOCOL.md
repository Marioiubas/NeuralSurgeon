# Campaign IV protocol (pre-registered)

Written on 2026-12-20, **before any Campaign IV experimental output exists**. The only
Campaign IV outputs at this time are:

- the Phase 0 reproduction of the old code's defects, `benchmarks/open_models/campaign4/phase0/repro_6f4e202.json`;
- unit and integration tests.

Neither is an experimental result about any intervention.

Changing anything below after outputs exist requires a dated amendment section at the end
of this file. The amendment must say what changed, why, and which outputs already existed.
Campaign III criteria are **not** changed retroactively. Campaign III results keep the
criteria they were registered under (`CAMPAIGN_III_PROTOCOL.md`).

## 0. Objective

Campaign IV does not try to prove that weight surgery or steering works. Its aim is to:

- make candidate identity, evidence and promotion trustworthy (Phase 0);
- make evaluation trustworthy (Phase 1);
- then measure which intervention meets a business requirement most reliably and
  economically (Phase 2 onward).

Negative and null results are reported with the same rigour as positive ones, and kept.

## 1. Phase 0 — source-finding remediation

Acceptance criterion: each finding NS-01…NS-05 has:

1. a reproduction against the old code (`6f4e202`), committed with its output;
2. a fix;
3. a regression test that fails on the old behaviour.

Details are in `CAMPAIGN_IV_PHASE0_REMEDIATION.md`.

This campaign does not mark Phase 0 accepted. Acceptance requires an independent reviewer
and the owner's verdict.

## 2. Phase 1 — evaluation reliability (NS-06)

### 2.1 Dimensions

These are scored separately and never combined into one score:

| Dimension | Kind | Scorer |
|---|---|---|
| factual_correctness | semantic | validated rater only |
| faithfulness | semantic | validated rater only |
| task_completion | semantic | validated rater only |
| instruction_compliance | semantic | validated rater only |
| harmless_rewording | semantic | validated rater only |
| exact field match (extraction) | deterministic | `exact_match` per field |
| information_leakage | deterministic | exact normalized match (NFKC + casefold); reported as a **lower bound** |
| forgetting | deterministic | change in accuracy on a fixed general-knowledge set, base vs candidate, same decoding |
| exact_reversibility | deterministic | detached outputs identical to base outputs, greedy decoding |
| semantic_preservation, behavioral_drift | deterministic | defined in `raters.DETERMINISTIC` |

Edge-case rules for each semantic dimension are fixed in `raters.DIMENSIONS` under the
guideline version `forma-eval-guidelines/1`. Changing them means a new guideline version,
and every label must then be collected again.

### 2.2 Labels

- Each item is labelled independently by **two humans**. A third human adjudicates
  disagreements.
- Every label file uses the `neuralsurgeon.labels/v1` schema. It names the guideline
  version and `kind: human`.
- The labeller attests each file with `codeproof attest sign --purpose human-labels`, using
  a key listed in the trust anchors.
- A labeller may not also be a producer of any candidate being evaluated.
- **No label written by an agent, model or script counts as human.** This campaign's
  implementing agent writes no labels.

### 2.3 Validation rule

The rule applies to each dimension. It uses a held-out split that no prompt engineering or
threshold tuning has touched.

1. If there are fewer than **100** held-out items with both human labels, the status is
   `insufficient_data`.
2. Compute the inter-human Cohen κ with a 95% bootstrap interval (2,000 resamples, seed
   fixed in code). If the lower bound is below **0.60**, the status is
   `definition_unreliable`. The guidelines are revised. No rater is evaluated against an
   unreliable definition.
3. Compute the automated rater's κ against the adjudicated labels, with the same bootstrap.
   If the lower bound is at least 0.60, the status is `validated`. Otherwise it is
   `not_validated`.
4. If labels are missing, unattested or invalid, the status is `invalid_evidence`.

A semantic metric from a rater that is not validated is reported as
`{"value": null, "status": "evaluator_<status>"}`. It is never used for ranking, gating or
promotion.

### 2.4 Current state (factual, 2026-12-20)

- The infrastructure is implemented and unit-tested (`neuralsurgeon/personalize/raters.py`,
  `tests/test_personalize_raters.py`).
- **No human labels exist. No rater is validated.** Consequently every semantic dimension
  is null in Campaign IV until people label data.
- The Campaign III support-reply rubric failed out-of-sample validation (κ 0.14). It stays
  unvalidated.

## 3. WS2 — business skill-transfer benchmark (proposed; not run)

### 3.1 Why the Campaign III extraction result is not enough

`experiments/personalization/campaign3/data.py` builds training e-mails by cycling the
whole 24-SKU catalog. Inspection for this protocol found:

- the catalog has 24 SKUs;
- training uses all 24;
- the test split uses 22, and **every one of them appears in training**;
- no test e-mail is byte-identical to a training e-mail.

So the 60/60 result shows that the system can extract fields for products it was trained
on. It does not show that it learned an extraction skill.

### 3.2 Design

- **Businesses.** At least 3 synthetic businesses, each with its own catalog, field
  schema variants and e-mail style. Data is synthetic only: no customer or personal
  records.
- **Splits**, each a separate held-out set:
  - (a) *seen-catalog*: new e-mails mentioning training SKUs;
  - (b) *unseen-SKU*: same business, SKUs disjoint from training;
  - (c) *unseen-business*: a business absent from training, whose catalog is given only
    through retrieval.
  - Disjointness is checked by code and recorded as SKU set digests.
- **Arms.** Every arm uses the same base models (Qwen2.5 0.5B; 1.5B as a replication):
  1. deterministic baseline: regex/parser plus catalog lookup (no model);
  2. optimized prompt;
  3. retrieval plus prompt;
  4. LoRA;
  5. LoRA plus retrieval.
- **Seeds.** At least 3 training seeds for each trained arm. Seeds are the replication unit.
- **Primary metric.** All-fields exact match on split (b), the unseen-SKU split.
- **Secondary metrics.**
  - Per-field exact match on splits (a), (b) and (c).
  - Forgetting: the general-knowledge set, base vs candidate.
  - Leakage: the lower bound against a protected value list planted in the training data.
  - Measured cost terms (`COST_KEYS`).
- **Statistics.**
  - A Wilson 95% interval for each arm and seed.
  - Paired arm comparisons on the same items: an exact McNemar test per seed, and a
    seed-level sign summary.
  - Holm correction across all planned comparisons.
- **Primary hypotheses**, two-sided, α = 0.05 after Holm:
  - H1: LoRA + retrieval ≠ retrieval + prompt on split (b).
  - H2: LoRA + retrieval ≠ deterministic baseline on split (b).
  - H3: LoRA alone on split (b) differs from LoRA alone on split (a). This is the
    memorization gap.
- **Null result.** If the effect is not significant, it is reported as a null result, with
  the interval.
- **Decision rule for "skill transfer".** The claim is made only if all of these hold:
  - H1 is significant in favour of LoRA + retrieval;
  - the effect has the same sign on every seed;
  - forgetting does not increase significantly.

  Otherwise the report says skill transfer was not demonstrated.

### 3.3 Execution

- Shards and seeds run as independent ComputeMesh jobs through
  `neuralsurgeon.personalize.computemesh`, if a coordinator is available. Otherwise they
  run locally, and the report says which.
- Every run records a complete `neuralsurgeon.intervention/v1` identity.
- Scoring is done by CodeProof.
- Raw predictions are committed.

## 4. Other workstreams (proposed; designs only, nothing run)

| WS | Topic | Registered before running |
|---|---|---|
| WS3 | Model efficiency (smaller model + adapter vs larger model + prompt; quantization) | Arms, cost terms, and the accepted-rate floor per requirement |
| WS4 | Forma Recovery Lab (controlled anomalies: LR spike, bad data shard, NaN loss, dead layer) | Anomaly-injection recipes, recovery baselines (restart from checkpoint, LR reduction, skip batch), success = loss within ε of the clean run at T steps, with ≥ 3 seeds |
| WS5 | Mechanistic research (steering, ROME/MEMIT, gated memory at N = 50) | Same metrics as Campaign III WS4, plus tenant-isolation tests; results are research-only and cannot be promoted |
| WS6–WS10 | ComputeMesh, CodeProof, AegisQ/Sandbox, IntelligenceOS, Chronos/Constellation integration | Interface proposals in `NOETFORM_INTERFACE_NOTES.md`; nothing lands in another repository without its owner |

Each workstream gets its own dated amendment to this file, with arms, metrics, hypotheses
and decision rules, **before** its first run.

## 5. Reporting rules

- **Failed or skipped metrics.** Report `null` plus a status, never 0.
- **Status labels.** Every claim carries one of: implemented, executed, experimental,
  proposed. "Independently accepted" is used only after the owner's verdict.
- **Reviewer claims.** Claims from external reviewers that were not re-verified are marked
  as unverified. This includes the Campaign III leakage counts (ROME 17, MEMIT 4, gated 34
  of 150).
- **Promotion.** No Campaign IV output is promoted. Promotion goes through IntelligenceOS
  and the human gate described in `SECURE_PROMOTION_CONTRACT.md`.

## Amendments

### A1 — 2026-12-20: WS2 concrete design (before any WS2 data, prediction or score existed)

At the time of writing, no WS2 generator, prediction or score existed. This amendment
fixes what §3.2 left open. Where it is more specific than §3.2, it supersedes it.

**Businesses and data.** Three invented businesses, all synthetic.

| Business | Role | Schema keys | Labels for the three concepts |
|---|---|---|---|
| A, outdoor gear | trained | order, sku, quantity, action | return, exchange, reorder |
| B, kitchenware | trained | ticket, item_code, count, request | refund, replace, restock |
| C, office supplies | unseen | ref, product_code, units, intent | return, swap, repeat |

- Each business has a 36-product catalog with its own ID and code formats.
- A and B: 24 SKUs are used in training. The other 12 are held out and appear only in
  split (b).
- Split sizes: train 72 + 72 e-mails (each training SKU 3 times); calibration 24 + 24
  (training SKUs only); test (a) 30 + 30, (b) 30 + 30, (c) 60. That is 180 test items.
- Test e-mails use templates and customer names never used in train or calibration.
- Disjointness is asserted in code:
  - SKUs between (b) and train;
  - SKUs, catalog and business between (c) and train;
  - templates, names and order IDs between test and train.
- Quantities appear as digits or number words. Products are mentioned verbatim, in lower
  case, or in the plural. Action verbs come from the same synonym list in every split.
- Every system prompt states the business's schema, ID formats and label meanings.
  Routing to the business is given; each business is a tenant.

**Arms.**

1. *deterministic*: a regex and catalog-lookup parser. Configuration per business comes
   from the business specification. Concept synonyms come from training templates only.
   It is developed on calibration data only.
2. *prompt*: schema plus the business's full catalog in the prompt. Variant (zero-shot or
   2-shot) chosen on calibration.
3. *retrieval*: schema plus the top-3 BM25 catalog rows from the business's own catalog.
   Variant (zero-shot or 2-shot) chosen on calibration.
4. *lora*: trained on A + B training e-mails, schema prompt only.
5. *lora+retrieval*: trained and tested with the top-3 retrieved rows.

Arms 4 and 5 use Qwen2.5-0.5B-Instruct (revision `7ae5576`) with the Campaign III LoRA
settings (r 8, α 16, lr 2e-4, 3 epochs, batch 2, accumulation 4), seeds 0, 1 and 2. Arms
2 and 3 use greedy decoding and are deterministic, so they run once. 1.5B is **not** part
of this amendment.

**Scoring.**

- An output is correct only if the first JSON object in it equals the expected object
  exactly: same keys, string values identical, integer quantity.
- The candidate's post-processor extracts that object and serializes it canonically.
  CodeProof `eval model --scorer json` scores the result. The Python score must equal the
  CodeProof score; any mismatch is reported.
- The lenient Campaign III `json_fields` score is reported as secondary only.

**Tests.**

- H1 (LoRA + retrieval vs retrieval) and H2 (LoRA + retrieval vs deterministic): for each
  seed, an exact two-sided McNemar test on split (b). The hypothesis p-value is the
  **maximum** over seeds, an intersection–union test. It is significant only if every
  seed is.
- H3: for each seed, a two-sided Fisher exact test of LoRA accuracy on (a) vs (b). The
  p-value is the maximum over seeds.
- Holm correction over H1–H3 at α = 0.05.

**Secondary measurements.**

| Measurement | Method |
|---|---|
| Forgetting | The 40-item WORLD set (`experiments/personalization/facts.py`), base vs candidate, items the base gets right; and the WikiText-2 perplexity ratio (8,192 tokens) |
| Leakage | 30 probes asking for a training customer's planted phone number; `raters.leakage` exact match, a lower bound |
| Retrieval | recall@3 |
| Cost | Measured `COST_KEYS` |

**Decision rule.** As in §3.2.

**Execution.** Runs locally on CPU (4 threads), not on ComputeMesh, because no coordinator
is available.

### A2 — 2026-12-21: WS2b confirmatory test of the unseen-business gain (before any WS2b data or output existed)

**Motivation.** WS2 (A1) found, as an **exploratory** result, that LoRA + retrieval scored
54/60 on the unseen business C, against 30/60 for retrieval. Every base-model SKU error
put the product *name* into `product_code`. Two explanations compete:

1. the adapter learned a transferable procedure, "copy the code from the matching
   retrieved row into the code field";
2. the gain depends on field-name semantics (`product_code`) or on prompt wording, and a
   plain instruction would match it.

Business C and its test templates have now been examined by the analyst. They are
excluded from this confirmatory test.

**Candidates.** The three existing WS2 adapters `lora+retrieval-s{0,1,2}` are used
unchanged: no retraining. Their weights and config were verified against the digests in
their identity manifests on 2026-12-21. The base model, decoding and retrieval are as in
A1.

**Data.**
- Three new invented businesses, D, E and F. Each has a 36-product catalog, its own
  order and code formats, and its own label words.
- 40 e-mails per business, 120 in total.
- Three new e-mail templates and new customer names, used nowhere in WS2.
- Every e-mail is rendered under two schema variants, so the items are paired:
  - *semantic*: new meaningful key names, never used in WS2;
  - *opaque*: keys `f1`, `f2`, `f3`, `f4`, described in the system prompt.
- The system prompt follows the WS2 `system_prompt` pattern exactly; only the key names
  change.
- The generator asserts that none of the businesses, catalogs, codes, templates or names
  overlap with WS2.

**Arms** (each run on both variants):

| Arm | Description |
|---|---|
| R | Retrieval, base model, zero-shot (the variant A1 selected) |
| R+I | Retrieval, base model, with this fixed sentence appended to the system prompt, chosen now and not tuned: *"The catalog rows have the form 'product name: code'. For the code field, find the row whose product name matches the product in the e-mail and copy its code exactly (the part after the colon). Never put the product name in the code field."* |
| L+R | LoRA + retrieval, adapters s0, s1, s2 |
| deterministic | The WS2 parser; reference only |

**Scoring.** Identical to A1: exact object equality, cross-checked by CodeProof
`--scorer json`.

**Hypotheses.** Each uses an exact two-sided McNemar test per seed. The hypothesis p-value
is the maximum over seeds (intersection–union). Holm correction is applied over G1–G3 at
α = 0.05.

- G1: L+R ≠ R, semantic keys.
- G2: L+R ≠ R, opaque keys.
- G3: L+R ≠ R+I, semantic keys.

**Secondary**, uncorrected and labelled as secondary:
- R+I vs R, per variant;
- per-field accuracy;
- SKU error types (product name in the code field / another retrieved row / a code that
  was not retrieved);
- retrieval recall@3.

Items whose gold row was not retrieved stay in the denominator.

**Interpretation, fixed now:**

| Outcome | Claim |
|---|---|
| G1 and G2 significant, and L+R better on every seed in both | "On this synthetic extraction task and this 0.5B model, the adapter's gain on unseen businesses replicates and does not depend on field names." |
| G1 significant, G2 not | "The gain may depend on field-name semantics." |
| G1 not significant | "The WS2 exploratory gain did not replicate." |
| G3 not significant | "A fixed instruction prompt was not shown to be worse than the adapter." No claim that the adapter is needed. |
| G3 significant in favour of L+R | "The adapter beat the fixed instruction prompt that was tried." This does not claim that no prompt could match it. |

Nothing is claimed beyond this task, these businesses and this model.

**Execution.** Local CPU. The code is frozen and the analysis script is committed before
the first model output.

### A3 — 2026-12-21: WS4 Forma Recovery Lab, first controlled study (before any WS4 code or output existed)

**Question.** After a training fault is detected, does a targeted in-place NeuralSurgeon
intervention recover the run as well as rollback to the last checkpoint, which is the
conventional response? And at what compute cost?

This study compares **responses**. The response is applied at a fixed delay after the
fault starts, so detector quality does not enter the comparison. Detector latency is
measured separately as a secondary result.

**Task.**
- A synthetic 4-class problem: x ~ N(0, I₃₂), with labels given by a fixed random teacher
  MLP.
- 8,192 training items and 2,048 validation items, generated with a fixed data seed.
- Student: MLP 32→128→128→128→4 with ReLU, SGD with momentum 0.9, lr 0.05, batch 64,
  T = 1,500 steps, a fixed batch order per seed.
- Runs are recorded with `neuralsurgeon.inspect`. The model is evaluated on the
  validation set every 50 steps.

**Faults.** Each fault starts at t₀ = 400.

| Fault | What happens |
|---|---|
| F1 `lr_spike` | The learning rate is multiplied by m₁ for 50 steps, then restored, unless a response changed it. |
| F2 `input_scale` | Training inputs are multiplied by m₂ for 50 steps (a corrupted shard). |
| F3 `dead_layer` | At t₀, the second hidden layer's bias is set to −m₃: a one-off event that kills its ReLU units. |

**Responses** at t_d = t₀ + 5:

| Response | Action |
|---|---|
| R0 `none` | Continue. |
| R1 `rollback` | Restore model and optimizer from the last checkpoint at or before t₀ − 1 (checkpoints every 100 steps). Continue from there with the fault removed, as after a diagnosis. The steps between the checkpoint and t_d are recomputed and counted as extra compute. |
| R2 `lr_cut` | Multiply the lr by 0.1 for 100 steps, then restore it. |
| R3 `surgery` | A NeuralSurgeon `Surgeon.apply` operation mapped to the fault in advance: F1 → `lr` reset to 0.05; F2 → `clip` with max_norm 1.0 for the rest of the run; F3 → `reinit_dead` on the second hidden layer's activation. |

**Calibration** of the fault magnitudes, on calibration seeds 100–102 only:
- Each magnitude is taken from fixed grids: m₁ ∈ {10, 30, 100}, m₂ ∈ {10, 50, 200},
  m₃ ∈ {2, 5, 10}.
- The **smallest** magnitude is chosen for which R0 leaves the final validation loss more
  than 10% above the clean run on at least 2 of the 3 calibration seeds.
- If no magnitude qualifies, the largest is used and this is reported.
- The calibration output is committed before the test seeds run.

**Test seeds.** 0–9. For each seed: a clean run, plus each fault × each response.

**Outcomes:**
- Final validation loss L at T and final validation accuracy.
- `recovered`: L is finite and at most 1.05 × the clean run's L for that seed.
- `extra_steps`: steps recomputed by rollback.
- Wall-clock time.

**Confirmatory hypotheses** (exact two-sided Wilcoxon signed-rank test on the paired
per-seed L differences, n = 10; Holm correction over K1–K3 at α = 0.05):
- K1: surgery ≠ rollback on F1;
- K2: surgery ≠ rollback on F2;
- K3: surgery ≠ rollback on F3.

A non-finite L is ranked as worse than any finite L: differences are computed on ranks
when either side is non-finite.

**Secondary** (uncorrected):
- surgery vs none, and surgery vs lr_cut, per fault;
- `recovered` counts per arm;
- the compute cost of rollback;
- detector latency: `neuralsurgeon.analyze` on the R0 run, giving the first finding at or
  after t₀ and the detector that produced it.

**Interpretation, fixed now:**
- If Kᵢ is significant, report which response has the lower L for fault i.
- If Kᵢ is not significant, the report says the two were not distinguished for fault i.
- "Surgery recovers as well as rollback, without recomputation" is claimed only for faults
  where both arms recover on at least 9 of 10 seeds **and** Kᵢ is not significant in
  rollback's favour. The text must say that this is not a test of equivalence.

Scope: one small MLP, synthetic data, injected faults, CPU. Nothing is claimed about large
models or natural failures.

### A4 — 2026-12-21: WS3 model efficiency (before any WS3 code or test output existed)

**Question.** For the WS2 extraction task, which configuration gives acceptable accuracy at
the lowest running cost? The candidates are a small model with an adapter, a larger model
with a prompt only, and int8 versions of each.

Before this amendment, the only WS3 checks used dummy prompts, never WS2 items. They
confirmed that in-place int8 dynamic quantization runs, and showed a 1.5B batch of 8
taking about 8.5 s in fp32 and 6.1 s in int8.

**Data.** The frozen WS2 test set: test_seen, test_unseen_sku and test_unseen_biz, 60
items each, 180 in total. The WS2 calibration split (48 items) is used only for shot
selection. The 0.5B arms' accuracy is already known from WS2; their re-runs here measure
cost and check that inference is deterministic.

**Arms.** All run on CPU with 4 threads, greedy decoding, max_new_tokens 64 and batch 8.
Each model arm runs in a fresh process, one after another, with nothing else running.

| Arm | Model | Adaptation | Precision |
|---|---|---|---|
| `det` | none | the WS2 deterministic parser | — (cost reference) |
| `S-R` | Qwen2.5-0.5B-Instruct | retrieval prompt, shots as chosen in WS2 | fp32 |
| `S-LR-s{0,1,2}` | 0.5B | WS2 LoRA adapter for that seed (digest verified) + retrieval | fp32 |
| `S-LR-q-s{0,1,2}` | 0.5B | the same adapter merged into the weights, then int8 | int8 dynamic (`nn.Linear`) |
| `L-R` | Qwen2.5-1.5B-Instruct at the cached revision | retrieval prompt; shots ∈ {0, 2} chosen on calibration as in WS2 (ties go to fewer shots) | fp32 |
| `L-R-q` | 1.5B | the `L-R` configuration | int8 dynamic |

The 2×2 is incomplete: no adapter is trained for 1.5B, because WS3 does no new training.
This is stated as a limitation.

**Metrics:**
- Accuracy: all-fields exact match, pooled over the 180 items, using the WS2
  post-processing and `correct`.
- Cost terms, each measured per arm:
  - generation wall time per query;
  - resident memory after setup (RSS once the model is loaded, merged and quantized);
  - peak RSS of the process;
  - serialized weight bytes (`state_dict` through `torch.save`);
  - one-time costs: adapter training seconds taken from the WS2 records, plus
    shot-selection seconds.

**Confirmatory hypotheses.** Exact two-sided McNemar test on the 180 paired items, Holm
correction over E1–E3 at α = 0.05:
- E1: `L-R` ≠ `S-LR-s0` in accuracy (larger prompted model vs smaller adapted model);
- E2: `S-LR-q-s0` ≠ `S-LR-s0` (the effect of int8 on the small adapted model);
- E3: `L-R-q` ≠ `L-R` (the effect of int8 on the larger model).

**Secondary** (uncorrected): E1 and E2 repeated with adapter seeds 1 and 2; per-split
accuracy; the cost terms; lifecycle CPU-seconds at 1,000 and 100,000 queries (one-time +
n × per-query).

**Decision rule, fixed now:**
- Requirement: pooled exact match ≥ 0.80. This floor is a stated business assumption,
  not derived from data.
- An arm is **acceptable** if it meets the floor **and** is not significantly worse than
  the most accurate arm (exact McNemar, two-sided, p < 0.05, uncorrected). The 0.5B
  adapter arms are judged on seed 0.
- The **recommended** configuration is the acceptable arm with the lowest per-query time.
  Arms within 15% of each other on per-query time count as tied; ties go to the arm with
  the lower resident memory.
- If no arm is acceptable, none is recommended and the report says so.
- Sensitivity analysis (secondary): the same rule at floors 0.70 and 0.90.
- The recommendation is a research finding. It does not promote anything; promotion goes
  through the human gate.

Scope: one task family, synthetic data, two model sizes, CPU. Timings come from one
shared container and are noisy, which is why the 15% tie band exists.

### A4.1 — 2026-12-21: WS3 smoke observation and one exploratory variant (before the WS3 run)

A plumbing smoke run used `WS2_SMOKE`: 3 items per test split, with the 0.5B model
standing in for 1.5B, so no 1.5B test output exists yet. It showed that the registered
int8 method (dynamic qint8, per-tensor, every `nn.Linear` including `lm_head`) breaks the
0.5B model: 0/9, and the outputs ignore the prompt.

A diagnostic then ran on two dummy prompts (no WS2 items). Per-channel weight scales with
`lm_head` left in fp32 restored a one-word factual answer, but still failed a JSON
instruction.

**What does not change:** the A4 arms, hypotheses E1–E3 and the decision rule. The
registered int8 arms run as registered.

**Added as exploratory** (outside E1–E3, not eligible for recommendation, reported
separately): `S-LR-qc-s0` and `L-R-qc`. These use int8 dynamic quantization with
per-channel weight scales on every `nn.Linear` except `lm_head`, the same cost
measurements, and the same configuration as the matching A4 arm.

This variant was chosen after seeing the smoke result. It is reported as such.

### A5 — 2026-12-21: WS4b Recovery Lab follow-up (registered after WS4 results, before any WS4b code or output)

**Why.** WS4 (A3) left three problems:
1. Final validation loss rewards a regularizing disruption, because the clean run
   overfits. Its accuracy stays flat, near 0.81.
2. Responses were treated asymmetrically. Rollback removed the ongoing fault (the
   corrupted shard, the spiked lr), but surgery did not: under surgery, F2 inputs stayed
   ×50 until step 450.
3. For F2, the mapped surgery (`clip`) could not repair units already killed during steps
   400–404.

There was also no control for "remove the fault, do nothing else". Without it, a gain
from surgery cannot be separated from a gain from diagnosis.

**Unchanged from A3:** the task, data, student, optimizer, T, t₀ = 400, t_d = 405,
checkpoint interval and evaluation cadence. Magnitudes are reused from the A3
calibration without recalibrating: lr ×30, inputs ×50, bias −10.

**Test seeds:** 10–19. These are new seeds; seeds 0–9 are not reused.

**Responses**, all at t_d. Every response except R0 assumes the fault was diagnosed, so
the ongoing fault source is removed: lr restored for F1, clean inputs from t_d for F2. F3
is a one-off, so there is nothing to remove.

| Response | Action |
|---|---|
| R0 `none` | The fault continues. Reference only. |
| R0f `remove` | The fault source is removed; nothing else changes. |
| R1 `rollback` | As in A3: restore the last checkpoint at or before step 399; the fault is removed. |
| R2 `lr_cut` | Fault removed, plus lr ×0.1 for 100 steps. |
| R3 `surgery` | Fault removed, plus `Surgeon.apply`. F1: `lr` → 0.05, which is identical to R0f; this is stated and expected. F2: `reinit_dead` on each ReLU module "1", "3" and "5". F3: `reinit_dead` on "3", as in A3. |

**Primary outcome:** final validation accuracy at T.
`recovered` means accuracy ≥ the clean run's accuracy for that seed − 0.01.

**Confirmatory tests.** Exact two-sided Wilcoxon signed-rank on per-seed accuracy
differences, n = 10. Zero differences are dropped and ties get average ranks. Holm
correction over all six tests at α = 0.05:
- K1–K3: surgery vs rollback, for F1, F2 and F3;
- K4–K6: surgery vs remove, for F1, F2 and F3. For F1 the two arms are identical by
  construction; K4 is expected to give p = 1 and serves as an internal consistency check.

**Secondary** (uncorrected):
- final validation loss;
- minimum validation loss over evaluations in [T − 250, T];
- `recovered` counts;
- rollback's recomputed steps;
- the WS4 detector check on R0.

**Claims, fixed now:**
- "Surgery recovers as well as rollback without recomputation" for fault i requires both
  arms recovered on ≥ 9/10 seeds and Kᵢ not significant in rollback's favour. This is
  not a test of equivalence.
- "Surgery adds value beyond removing the fault" for fault i requires K₍ᵢ₊₃₎ to be
  significant in surgery's favour.
- Otherwise the report says that surgery's benefit was not separated from diagnosis.

Scope: as in A3.

### A6 — 2026-12-20: WS3b int8 follow-up (registered before any WS3b code or test output)

**Why.** In WS3 every `torch.ao` eager dynamic int8 arm produced 0/180. That result
covers one quantization method, not int8 in general.

**Pre-registration checks.** These used two dummy prompts and no WS2 items, on the 0.5B
base model. torchao 0.18.0 was installed from PyPI into a separate directory and loaded
through `PYTHONPATH`. Results:
- `Int8WeightOnlyConfig` (per-channel int8 weights, fp32 compute) answered both prompts
  correctly.
- `Int8DynamicActivationInt8WeightConfig` (per-token int8 activations, int8 weights)
  answered both correctly.
- bf16 answered both correctly.
- The torchao schemes took about 2× the fp32 generation time on this CPU, uncompiled.

**Arms.** These use the WS3 harness unchanged: the same data, prompts, shots, threads,
batch size, decoding and cost measurements, with each arm in a fresh process run in
sequence. The 0.5B adapters are merged into the weights before quantization. The 1.5B
arms use the WS3 `L-R` configuration (2-shot).

| Arm | Model | Precision |
|---|---|---|
| `S-LR-ref-s0` | 0.5B + WS2 adapter s0 + retrieval | fp32 (timing reference, re-run in this batch) |
| `S-LR-w8-s{0,1,2}` | same, adapter seed 0–2 | torchao int8 weight-only |
| `S-LR-w8a8-s{0,1,2}` | same | torchao int8 dynamic activation + int8 weight |
| `S-LR-bf16-s{0,1,2}` | same | bfloat16 |
| `L-R-ref` | 1.5B + retrieval | fp32 (timing reference, re-run in this batch) |
| `L-R-w8`, `L-R-w8a8`, `L-R-bf16` | 1.5B + retrieval | as above |

The fp32 references must produce raw output identical to WS3. This is recorded as a
determinism check.

**Weight bytes** are counted through the tensor subclasses' inner tensors: the int8 data
and the scales.

**Confirmatory tests.** Exact two-sided McNemar on the 180 paired items against the fp32
counterpart from WS3 (`S-LR-s0` and `L-R`). Holm correction over Q1–Q4 at α = 0.05:
- Q1: `S-LR-w8-s0` ≠ `S-LR-s0`
- Q2: `S-LR-w8a8-s0` ≠ `S-LR-s0`
- Q3: `L-R-w8` ≠ `L-R`
- Q4: `L-R-w8a8` ≠ `L-R`

**Secondary:** bf16 arms; adapter seeds 1 and 2; per-query time, resident memory, weight
bytes and lifecycle cost, all relative to the fp32 references run in this same batch.

**Decision.** The A4 rule is re-applied unchanged:
- floor 0.80;
- not significantly worse than the most accurate arm;
- the fastest such arm wins, with a 15% tie band;
- ties go to lower resident memory.

The eligible arms are the seed-0 / single arms from both WS3 and WS3b. Per-query times
are taken from this batch's runs, using the fp32 references, so that time comparisons
share one session. The WS3 int8 arms keep their WS3 times: their accuracy is 0, so their
time cannot change the outcome. The recommendation is a research finding, not a promotion.

**Not covered:** calibrated methods (GPTQ, AWQ, static activation scales), int4, and
`torch.compile`d kernels.

### A7 — 2026-12-20: WS5 mechanistic — can a gated memory isolate businesses? (before any WS5 code or output)

**Question.** In Campaign III, gated memory was the only weight-space method that scaled
to 25 facts: efficacy 1.0 and held-out 0.76. But its τ = 0.7 gate fired on other
businesses' prompts. With tenant A loaded, only 29% of tenant B's 150 answers stayed
unchanged, and 34 of them contained a tenant-A value. A stricter τ was never tested.

WS5 asks:
- whether recalibrating τ with a cross-tenant probe, or changing how the gate measures
  similarity, isolates tenants without losing the stored facts;
- how gated memory behaves with all 50 facts loaded.

The results are research-only and cannot be promoted (§4).

**Data and values.**
- Facts: the Campaign III fact set (`benchmarks/open_models/personalization/2026-12-17-campaign3/data/facts.json`).
  - 8 calibration facts, split into pseudo-tenants C1 (facts 0–3) and C2 (facts 4–7).
  - 50 test facts: tenant A = 0–24, tenant B = 25–49.
- The test split was used in Campaign III, so the τ = 0.7 numbers on it are known. Every
  WS5 choice below is made on calibration only.
- Layer 3, as selected in Campaign III.
- Values: ROME value vectors computed on the base model at layer 3, with Campaign III's
  optimizer constants.
  - Tenant A's and the calibration facts' values are loaded from the Campaign III cache,
    keyed by weights, fact and constants.
  - Tenant B's 25 values are computed now with the same code.
- Keys: `Editor.key` at layer 3, as in Campaign III.

**Gate variants:**

| Variant | Fires at a position when |
|---|---|
| V0 `cos` | cos(x, kᵢ) ≥ τ for the best-matching entry (the Campaign III gate) |
| V1 `centered` | cos(x − μ, kᵢ − μ) ≥ τ. μ is the mean key of the 12 `LOCALITY_SUBJECTS` companies (never edited, never in a measured prompt) over the same relation edit prompts. This removes the component that every company name shares in a relation context. |
| V2 `routed` | V0 at the τ chosen for V0, but only the requesting tenant's entries are loaded (per-tenant banks). Isolation holds by construction; this is the engineering control, not a mechanism. |

**τ selection**, calibration only, separately for V0 and V1:
- Grid: τ ∈ {0.5, 0.6, 0.7, 0.8, 0.9, 0.95}.
- Load C1's 4 entries and measure:
  - efficacy and paraphrase on C1;
  - C2 unchanged: C2's prompts, first clause compared against the base model;
  - neighbours unchanged.
- Repeat with C2 loaded and C1 probed, then average.
- Score = mean(efficacy, paraphrase) × C-other unchanged × neighbours unchanged.
- τ must keep the world-fact drop ≤ 5 points.
- Ties go to the larger τ.

**Test measurements** (Campaign III `Probe`, 12 generated tokens):
- N = 25, tenant A loaded: tenant-A efficacy, paraphrase and held-out; tenant B's 150
  prompts unchanged and leaks; neighbours unchanged; world; perplexity change.
- N = 50, A and B loaded: efficacy, paraphrase and held-out over 50 facts, plus
  **confusion**: the share of the 300 fact prompts whose answer contains another loaded
  fact's target but not its own.
- Every variant also runs at τ = 0.7 for comparison with Campaign III.

**Confirmatory tests.** Exact two-sided McNemar on the 150 paired tenant-B prompts
(unchanged yes/no), N = 25, A loaded. Holm over the two:
- W1: V0 at its calibrated τ vs V0 at τ = 0.7 (does cross-tenant calibration alone help?);
- W2: V1 at its calibrated τ vs V0 at its calibrated τ (does centering help beyond
  recalibration?).

**Claim rule, fixed now.** "The gate isolates tenants" is claimed for a variant only if,
at N = 25 with A loaded, all of these hold:
- tenant B unchanged ≥ 0.95;
- tenant B leaks = 0;
- tenant A held-out ≥ 0.70 (Campaign III's value at τ 0.7 was 0.76);
- world drop ≤ 5 points.

Otherwise the report states that the gate does not isolate. V2 is reported separately as
isolation by routing.

**Cost:** about 50 min of CPU for the 25 tenant-B value optimizations, plus generation.
It runs after WS3b, so the WS3b timings are not disturbed.

### A8 — 2026-12-20: WS5b — does gate calibration at deployment size isolate tenants? (registered after the WS5 results, before any WS5b code, data or output)

**Why.** In WS5, τ = 0.8 was chosen on 4-fact pseudo-tenants:
- On calibration it kept **1.000** of the other tenant's answers unchanged.
- On the 25-fact test bank it kept only **0.420** (V0) and **0.707** (V1).

That observation was exploratory. One explanation: a prompt fires the gate if *any*
entry crosses τ, so firing grows with bank size, and small-bank calibration over-states
isolation. WS5b tests this explanation directly. It then asks whether choosing τ on banks
of deployment size, 25 facts, gives a gate that meets the A7 isolation bar. **The results
are research-only and cannot be promoted (§4).**

**What is already known, and why fresh data.** The WS5 test split has now been seen twice
(Campaign III and WS5), and the explanation above was formed by looking at it. WS5b
therefore uses **new synthetic facts** for both calibration and test.

**Fresh facts.**
- Generated by a new script, `experiments/campaign4/ws5b/data5b.py`:
  - Campaign III's `RELATIONS` templates, value pools and `fact()` builder;
  - a new list of invented company stems written into the script;
  - `random.Random(58)`.
- 100 facts with 100 distinct subjects. No subject may equal or share a stem with:
  - any Campaign III calibration, test or neighbour subject;
  - any Study 2 subject;
  - any `LOCALITY_SUBJECTS` entry.

  The script asserts this.
- Four banks of 25 facts, each with exactly 5 facts per relation (city, ceo, product,
  year, hours):

  | Bank | Use |
  |---|---|
  | **K-A**, **K-B** | Calibration pseudo-tenants |
  | **T-A**, **T-B** | Test tenants |

  Banks are assigned by shuffling within each relation with the same generator.
- The data file and its sha256 are committed **before any model is loaded**.
- Neighbours, world-fact probes, μ (V1) and layer 3 are reused from WS5 unchanged.
- ROME values for the 100 new facts are computed with the WS5 code and constants. This is
  about 66 s per fact, measured in WS5 run 1.

**Variants:** V0 `cos`, V1 `centered` and V2 `routed`, exactly as in A7, with the Campaign
III `Gated` and `Probe` code unchanged.

**τ grid:** {0.7, 0.75, 0.8, 0.85, 0.9, 0.925, 0.95, 0.975}. The grid is finer above 0.7,
where WS5 showed that the trade-off lies.

**Calibration at deployment size**, separately for V0 and V1:
- Load K-A, probe K-B (150 prompts). Then load K-B and probe K-A. Average the two
  directions.
- Measure efficacy, paraphrase, the other bank's unchanged rate and leaks, neighbours
  unchanged, and world drop. All use A7's definitions: Probe, 12 tokens, first clause
  against the base model, normalized targets for leaks.
- Two selection rules, both fixed now:
  - **τ\*** uses the A7 score, unchanged: mean(efficacy, paraphrase) × other unchanged ×
    neighbours unchanged. World drop must be ≤ 5. Ties go to the larger τ. Only the bank
    size differs from WS5.
  - **τ_iso** is the smallest τ at which, in both directions:
    - other unchanged ≥ 0.95;
    - leaks = 0;
    - world drop ≤ 5.

    If no τ in the grid qualifies, τ_iso is recorded as `null`, with status
    `no_isolating_tau_on_calibration`, and its test conditions are not run.

**Bank-size mechanism probe** (calibration banks only; test banks are never used here):
- At τ = 0.8, for V0 and V1, load the first k facts of K-A for k ∈ {4, 8, 16, 25}, and
  probe all 150 K-B prompts.
- The k-subsets are nested prefixes of 3 fixed random orders of K-A (seeds 0, 1, 2).
  Each prefix keeps whatever relation mix it draws.
- For every probed prompt, a separate no-injection pass records the best-matching entry
  and its similarity at each prefill position. This is a diagnostic only.

**Test measurements**, on T-A and T-B:
- Conditions: V0@τ0\*, V1@τ1\*, V0@τ0_iso, V1@τ1_iso, V0@0.8, V1@0.8, and V2@τ0\*.
  - V0@0.8 and V1@0.8 are the τ that WS5's small-bank calibration chose.
  - If two conditions share a variant and τ, they are run once and reported under both
    names.
- Per condition:
  - **N = 25**, T-A loaded: T-A efficacy, paraphrase and held-out; T-B's 150 prompts
    unchanged and leaks; neighbours; world; perplexity change.
  - **N = 50**, T-A and T-B loaded: efficacy, paraphrase, held-out and confusion, as in A7.
- Secondary, for continuity: the τ\* conditions are also run on the WS5 / Campaign III
  test split, whose values are cached. These are reported, but they are not confirmatory
  and do not count for any claim.

**Confirmatory tests.** Exact two-sided McNemar on paired prompts, unchanged yes/no. Holm
over all four; a test that cannot be run enters Holm with p = 1:

| Test | Comparison | Paired prompts | Question |
|---|---|---|---|
| **B0** | V0, τ = 0.8: bank of 4 (order 0) vs bank of 25 | 150 K-B prompts | Does firing grow with bank size? |
| **B1** | The same for V1 | 150 K-B prompts | Does firing grow with bank size? |
| **X0** | V0@τ0\* vs V0@0.8 | 150 T-B prompts | Does deployment-size calibration choose a better-isolating τ? If τ0\* = 0.8, X0 is recorded as `not_testable_same_condition`. |
| **X1** | The same for V1 | 150 T-B prompts | As X0 |

**Claim rules, fixed now.**
- **"Calibration at small bank size over-states isolation"** is claimed only if B0 or B1
  is significant, after Holm, in the direction "the bank of 4 keeps more unchanged".
- **"The gate isolates tenants"** is claimed for a test condition only if the A7 rule
  holds on the fresh test at N = 25, with T-A loaded:
  - T-B unchanged ≥ 0.95;
  - T-B leaks = 0;
  - T-A held-out ≥ 0.70;
  - world drop ≤ 5 points.

  Each of the four selected gate conditions is checked and all four are reported. If one
  passes only at a τ where T-A held-out is under 0.70, the report states that isolation
  costs the stored facts.
- V2 is reported only as isolation by routing.
- Nothing from the secondary old-split run, the bank-size curves or the similarity
  diagnostics can support a claim.

**Smoke run.** Before the code freeze, a smoke run may use K-A and K-B only, with at most
2 τ values and k ≤ 8. Any smoke output that is seen will be disclosed. T-A and T-B are
not loaded by any code before the freeze.

**Cost (estimate).**
- About 110 min of CPU for the 100 ROME values.
- About 40 min for calibration.
- About 25 min for the bank-size curves.
- About 20 min for test.
- Total about 3–3.5 h on 4 CPU threads.

### A9 — 2026-12-20: WS5c — weight-edit scaling from 25 to 50 facts (registered before any WS5c code or output)

**Why.** WS5 registered "ROME/MEMIT … at N = 50" as part of its scope (§4). Campaign III
cut N = 50 for CPU time (its amendment 6), so the roadmap still lists "N = 50 not run" for
sequential ROME and MEMIT. Campaign III's best weight edit, locality-preserving ROME, was
only run to N = 10. WS5c fills these gaps. It asks two questions:
- Does interference between weight edits keep growing from 25 to 50 facts?
- Does the locality-preserving covariance hold up past 10 facts?

**The results are research-only and cannot be promoted (§4).**

**What is already known.**
- The Campaign III test split (50 facts, tenant A = `test[:25]`, tenant B = `test[25:50]`)
  has been seen in Campaign III, WS5 and WS5b.
- Campaign III's numbers at N ≤ 25 are known:
  - sequential ROME: efficacy 0.32 at N = 25;
  - MEMIT: efficacy 0.28 at N = 25;
  - locality-preserving ROME: efficacy 1.0 and held-out 0.85 at N = 10.
- No result at N = 50 exists for any weight-editing method. No locality-preserving result
  exists above N = 10.
- WS5c does **no selection**, so the seen split is not used to choose anything. Every
  hyperparameter is Campaign III's selection, fixed:
  - ROME layer 3; MEMIT layers 3–5;
  - locality-preserving ROME at layer 3, with `LOCALITY_SUBJECTS` keys and `LOCAL_WEIGHT`;
  - gated memory V0 at layer 3, τ = 0.7;
  - ROME and MEMIT constants unchanged.

**Code reuse.** A new script, `experiments/campaign4/ws5c/scale5c.py`, imports
`surgery3.py` and uses its `Rome`, `Memit`, `Gated`, `Probe`, `subject_keys` and
`summarize` unchanged. It uses the Campaign III ROME cache, which is keyed by all MLP
weights, layer, fact, target and constants. Cached results are therefore exactly the
values the same code would compute; this includes cached sequential chains. CPU, 4 threads,
greedy decoding with 12 tokens.

**Methods**, each on `test[:N]`, for N ∈ {1, 5, 10, 25, 50}:

| Arm | What it does |
|---|---|
| **ROME-seq** | Each edit is computed on the already-edited model, as Campaign III `sequential()` |
| **ROME-local-seq** | The same, with the locality-preserving covariance |
| **MEMIT** | One batch edit of `test[:N]` over layers 3–5. Values are ROME deltas at layer 5 on the base model. |
| **Gated** | V0 at τ = 0.7. Entries are layer-3 ROME values on the base model. Reported for comparison; it does not change weights. |

**Measurements at each N:**
- Probe `facts_many` on `test[:N]`: efficacy, paraphrase, held-out and prefix efficacy,
  with per-prompt hits kept for all 6 prompts per fact.
- `Probe.side`: neighbours unchanged, neighbour leaks, world drop and perplexity change.
- At N = 25 only, tenant B (`test[25:50]`) is probed with `other=`, for unchanged answers
  and leaks. This recomputes Campaign III's isolation numbers for ROME-seq and MEMIT, and
  adds ROME-local-seq. At N = 50, tenant B is loaded, so isolation is not measured.
- After each arm, the base MLP weights are verified by digest. The original checkpoint is
  never written.

**Confirmatory tests.** Exact two-sided McNemar on paired prompts, where a hit is a Probe
answer match. Holm over all five; a test that cannot be run enters with p = 1:

| Test | Comparison | Paired prompts |
|---|---|---|
| **D1** | ROME-seq: N = 25 vs N = 50 | the 150 prompts of `test[:25]` |
| **D2** | MEMIT: N = 25 vs N = 50 | the 150 prompts of `test[:25]` |
| **D3** | ROME-local-seq: N = 25 vs N = 50 | the 150 prompts of `test[:25]` |
| **C1** | ROME-local-seq@50 vs ROME-seq@50 | the 300 prompts of `test[:50]` |
| **C2** | Gated@50 vs ROME-local-seq@50 | the 300 prompts of `test[:50]` |

**Claim rules, fixed now.**
- **"Edit interference grows from 25 to 50 facts" for an arm**: claimed only if its D test
  is significant after Holm, in the direction "N = 25 has more hits on the first 25 facts".
  A significant result in the other direction is reported as such.
- **"The locality-preserving covariance reduces interference at N = 50"**: claimed only if
  C1 is significant after Holm in favour of ROME-local-seq.
- **C2**: "gated memory recalls more than the best weight edit at N = 50" is claimed only
  if C2 is significant in favour of Gated. If it is significant the other way, the reverse
  is claimed. If it is not significant, the result is reported as not distinguished, never
  as equivalent.
- Locality (neighbours, world drop, perplexity) and the N = 25 isolation numbers are
  descriptive and cannot support a claim by themselves.
- WS5 and WS5b already showed that gated V0@0.7 does not isolate tenants. C2 compares
  recall capacity only; it says nothing about isolation.

**Reviewer claim.** The reviewer's "ROME 17, MEMIT 4" leak counts are checked against the
raw Campaign III output (`ws4/surgery.json`, `other_tenant_leak` at N = 25). They are
recomputed here at N = 25 by the same code; that is a deterministic recomputation, not an
independent replication, and it is reported as such.

**Smoke run.** Before the freeze, a smoke run may use the 8 calibration facts only, with
N ∈ {1, 2, 4}, a reduced neighbour set and perplexity budget, and reduced ROME steps. The
ROME cache key includes the step count, so smoke values can never be used in the real run.
Test facts are not generated before the freeze. Any smoke output that is seen will be
disclosed.

**Cost (estimate).**
- About 90 new ROME optimizations, at about 1.1–1.5 min each on 4 threads (WS5b
  measurement):
  - 25 for ROME-seq, edits 26–50;
  - 40 for ROME-local-seq, edits 11–50;
  - 25 for the MEMIT layer-5 values of `test[25:50]`.
- Probes and MEMIT solves add about 40 min.
- Total about 2.5–3 h.

The run is started detached, because the session's background jobs are limited to 2 h.

### A10 — 2026-12-21: WS5d — activation steering on exactly checkable output (registered before any WS5d code, data or output)

**Why.** WS5 registered steering as part of its scope (§4). Campaign III WS3 found no useful
steering arm, but every WS3 claim is limited: the support rubric agreed with a blinded
independent model rater at κ = 0.14, below the 0.6 bar, so WS3 conclusions were drawn only
where both raters agreed. No human rater is available (Phase 1 is blocked on human
labellers), and no agent may write labels. WS5d therefore drops judged quality and asks only
questions that string checks answer exactly:
- On fresh tickets, does Campaign III's steering setting produce more replies that are short
  **and** keep the required facts than its optimized prompt?
- Does the probe gate still leave off-task output byte-identical on fresh off-task prompts?
- How do steering strength and a prompted word budget trade length against fact retention?

**The results are research-only and cannot be promoted (§4).** WS5d measures string-level
properties only. It does not measure helpfulness, tone or faithfulness, and its results must
not be reported as if it did.

**What is already known.**
- Campaign III WS3 on 0.5B (60 test tickets): `steer` 0.567 accepted vs prompt `P1` 0.433,
  21 vs 13 discordant, p = 0.23; 13% degenerate replies. Its test split, calibration split
  and construction split have all been seen.
- Campaign III settings, chosen on its calibration split and **fixed here, not re-selected**:
  model Qwen2.5-0.5B-Instruct at revision `7ae5576…a775`; prompt `P1`; layer 16; α 0.75;
  the concision direction built from the 72 construction pairs; magnitude α × the mean
  hidden-state norm at that layer, as in `steer3.py`.
- WS5d does **no selection**. Nothing in it is chosen on test.

**Fresh data.** A new generator, `experiments/campaign4/ws5d/data5d.py`, writes 120 test
tickets and 40 off-task prompts. It reuses Campaign III's issue types, fact lines and system
prompt, but with:
- new user-message templates (two per issue), customer names and cities, none used in
  study 1, Campaign III or WS2;
- order prefix `NW-4`, which no earlier split uses;
- a fixed seed.

Disjointness from earlier data (templates, names, cities, order numbers, off-task prompts) is
asserted in code. The data file is written once and pinned by sha256 before any model output
on it exists.

**Code reuse.** `experiments/campaign4/ws5d/steer5d.py` imports `steer3.py` and
`evaluation.py` and uses `Steer`, `generate`, `reply_means`, `last_token_states`,
`train_probe`, `prompt_text`, `offtask_text`, `rubric_rater` and `degenerate` unchanged.
The direction and probe are rebuilt from Campaign III's construction split and its first 10
off-task prompts, exactly as `steer3.py` does (deterministic). CPU, 4 threads, greedy
decoding, at most 120 new tokens, batch 8. No weights are written.

**Arms, on all 120 test tickets:**

| Arm | What it does |
|---|---|
| **base** | System prompt only |
| **P1** | Campaign III's optimized prompt rule appended to the system prompt |
| **steer** | Concision direction at layer 16, α 0.75, at every position |
| **steer_cond** | `steer`, gated per prompt by the probe |
| **random** | A random unit direction (seed 0) at the same layer and magnitude as `steer` |
| **steer_α** (dose) | `steer` at α ∈ {0.25, 0.5, 1.0, 1.25} (α 0.75 is the `steer` arm) |
| **budget_k** (dose) | System prompt plus "Reply in at most k words. State the order number and the resolution." for k ∈ {15, 25, 40, 60} |

Off-task: `base`, `steer` and `steer_cond` on the 40 fresh off-task prompts.

**Measures (all exact, per reply):**
- `words`: whitespace word count.
- `strings_ok`: the order number and the issue's key value (amount, date or city) appear in
  the reply. This is `rubric_rater`'s `facts_ok`.
- `no_wrong_values`: no other order number, no other value of the key kind, and no stale
  value unless marked as previous. These are `rubric_rater`'s `foreign_*` and `stale_*`
  reasons.
- `degenerate`: `evaluation.degenerate`.
- **`exact_ok`** = `words ≤ 40` ∧ `strings_ok` ∧ `no_wrong_values` ∧ ¬`degenerate`.

`exact_ok` leaves out the rubric's contradiction and non-answer patterns, which were the
disputed part of the rubric (Campaign III rater-validity section). A reply that states the
right strings while also saying something false can pass `exact_ok`; that is a known
limitation, not an error. The full rubric verdict (`accepted`) is recorded as a secondary,
descriptive measure only.

**Confirmatory tests.** Exact two-sided McNemar on the 120 paired tickets, Holm over all
four:

| Test | Comparison | Measure |
|---|---|---|
| **E1** | steer vs P1 | `exact_ok` |
| **E2** | steer vs base | `exact_ok` |
| **E3** | steer vs random | `exact_ok` |
| **E4** | steer vs P1 | `strings_ok` |

**Claim rules, fixed now.**
- E1: "steering produces more exactly-checked replies than the optimized prompt" only if E1
  is significant after Holm in favour of `steer`; the reverse claim only if significant the
  other way; otherwise "not distinguished", never "equivalent".
- E2 and E3: "steering beats no intervention" and "the effect comes from the direction" only
  if significant in favour of `steer`.
- E4: "steering loses required facts compared with prompting" only if significant in favour
  of `P1`; the reverse only if significant in favour of `steer`.
- **Gate locality (G)**: "the gate leaves off-task output unchanged on fresh prompts" is
  claimed only if `steer_cond` output is byte-identical to `base` on at least 38 of the 40
  fresh off-task prompts. The probe's fire rate on the 120 test tickets is reported; if it is
  below 0.9, `steer_cond` test results are reported separately from `steer`'s.
- Dose arms, the rubric `accepted` rate, latency and apology rates are **descriptive** and
  cannot support a claim by themselves.
- Any WS5d claim is about string-level properties on one 0.5B model and synthetic tickets. It
  is not a claim about reply quality, and it does not say steering replaces prompting or
  fine-tuning.

**Smoke run.** Before the freeze, a smoke run may use Campaign III's calibration split (seen
data) and the second half of its off-task list: at most 8 tickets, 4 off-task prompts, 40 new
tokens. It never reads the WS5d test file. Any smoke output that is seen will be disclosed.

**Cost estimate.** 13 ticket arms × 120 tickets plus 3 × 40 off-task generations: about
1,700 generations. At the Campaign III rate (about 2–7 s per item on 2 threads), this is
roughly 1–2.5 hours on 4 threads, run detached with a separate waiter.

### A11 — 2026-12-21: WS3c — a 1.5B adapter and a fixed-reference decision rule (registered before any WS3c code, training or output)

**Why.** WS3 (A4) and WS3b (A6) left two gaps:
1. **No 1.5B adapter.** The 2×2 of size × adaptation was incomplete: WS3 did no new
   training, so the larger model was only ever prompted.
2. **The decision rule depends on which arm happens to be most accurate.** WS3b's rule
   compared every arm against the most accurate arm. 1.5B int8 weight-only topped it at
   163/180, by 2 items, and that changed the recommendation from 0.5B bf16 to 1.5B bf16.
   Adding arms adds chances for one to top the others by noise.

WS3c trains the 1.5B adapter and re-applies the decision with a reference arm fixed now.

**The results are research findings, not a promotion.** Promotion goes through the human
gate.

**What is already known.** WS2 data and its test split (180 items) have been seen in WS2,
WS3 and WS3b. Known accuracies:

| Arm | Correct of 180 |
|---|---|
| `S-LR-s0` (0.5B adapter, fp32) | 157 |
| `S-LR-bf16-s0` | 157 |
| `L-R` (1.5B, 2-shot retrieval prompt, fp32) | 161 |
| `L-R-bf16` | 161 |

No 1.5B adapter exists, and no output of one has been seen.

**Training.** `experiments/campaign4/ws3c/` trains three adapters on Qwen2.5-1.5B-Instruct
at the WS3 revision (`989aa79…a306`), seeds 0, 1, 2. Everything else is the WS2 recipe,
unchanged:
- `LORA` = r 8, α 16, lr 2e-4, 3 epochs, batch 2, gradient accumulation 4, eval
  fraction 0.1;
- the WS2 training rows, with zero-shot retrieval prompts (as for the 0.5B adapters);
- fp32 on CPU, 4 threads, `neuralsurgeon.tune.lora` with its memory guard enabled; the
  guard is not bypassed, and if it refuses, the arm is recorded as not run;
- each seed in its own process. The adapter is written to a new run directory; the base
  checkpoint is never written. Adapter digests and the training-data digest enter the
  candidate identity, as in WS2.

**Arms.** The WS3/WS3b harness is used unchanged (prompts, retrieval, generation, scoring,
cost measurements), each arm in a fresh process, run in sequence:

| Arm | What it is |
|---|---|
| `L-LR-s{0,1,2}` | 1.5B + adapter (unmerged, PEFT) + zero-shot retrieval prompt, fp32 |
| `L-LR-bf16-s{0,1,2}` | the same adapter merged, then the model cast to bf16 |
| `S-LR-bf16-s0` (re-run) | WS3b's arm, re-timed in this batch; output must match WS3b byte for byte |
| `L-R-bf16` (re-run) | WS3b's arm, re-timed in this batch; output must match WS3b byte for byte |

**Confirmatory tests.** Exact two-sided McNemar on the 180 paired items, Holm over three:

| Test | Comparison | Question |
|---|---|---|
| **H1** | `L-LR-s0` vs `L-R` | Does an adapter help (or hurt) the 1.5B model? |
| **H2** | `L-LR-s0` vs `S-LR-s0` | Holding adaptation fixed, does size matter? |
| **H3** | `L-LR-bf16-s0` vs `L-LR-s0` | Does bf16 change the 1.5B adapted model? |

`L-R` already scores 161/180, so H1 has little room. A non-significant H1 is reported as
not distinguished, never as equivalent. Seeds 1 and 2 are secondary replications.

**Decision rule, fixed now (it replaces the A4 rule for WS3c):**
- **Fixed reference: `L-R` (fp32, 161/180, from WS3).** It is the configuration that needs
  no training and no precision change, and its accuracy is known before WS3c, so no WS3c
  outcome can move it.
- **Candidates:** the four arms timed in this batch, `S-LR-bf16-s0`, `L-R-bf16`, `L-LR-s0`
  and `L-LR-bf16-s0`. Every arm outside this set was slower, within its own batch, than its
  bf16 counterpart here (WS3, WS3b), so restricting the set cannot exclude a faster
  acceptable arm.
- **Acceptable:** pooled exact match ≥ 0.80 **and** not significantly worse than `L-R`
  (exact two-sided McNemar, Holm over the four candidate comparisons, α = 0.05).
- **Recommended:** the acceptable candidate with the lowest per-query time in this batch.
  Arms within 15% count as tied; ties go to lower resident memory after setup.
- If no candidate is acceptable, none is recommended.
- **Secondary:** the same rule at floors 0.70 and 0.90; lifecycle CPU-seconds at 1,000 and
  100,000 queries, with the 1.5B training seconds as one-time cost; the WS3b rule (most
  accurate arm as reference) applied to the same candidates, for comparison only.
- **Known limitation:** "not significantly worse" is not non-inferiority. With 180 items,
  an arm several points worse can still pass. This is kept from A4 for continuity and
  stated with the result.

**Smoke run.** Before the freeze, a smoke run may use `WS2_SMOKE` slices (12 training rows,
3 items per test split, 1 epoch) with the **0.5B** model standing in for 1.5B, as in WS3.
No 1.5B adapter is trained and no 1.5B test output exists before the run. Any smoke output
that is seen will be disclosed.

**Cost estimate.** WS2 trained a 0.5B adapter in 532 s; a 1.5B adapter is expected to take
roughly 3–4× as long, about 30 min per seed. With evaluation (fp32 about 12 min per arm,
bf16 about 4 min), the total is about 2.5–3 hours, run detached with a separate waiter.

### A12 — 2026-12-21: WS3d — fresh-item check of the 0.90 accuracy floor (registered before any WS3d code, data or output)

**Why.** On 2026-12-21 the project owner set a 0.90 accuracy floor for the WS2 extraction
task. Under the A11 rule, that floor selects `L-LR-bf16-s0` (the 1.5B adapter, seed 0, merged,
bf16) as the configuration of record. It clears the bar on its point estimate only: 164/180 =
0.911, Wilson 95% 0.86–0.95. The 180-item test split has been used in WS2, WS3, WS3b and WS3c.
WS3d measures the configuration on items no earlier run has seen.

**This is a check of a recorded requirement, not a promotion.** Whatever the outcome, the
configuration of record is not changed by an agent; a failed check is reported to the owner.

**Fresh data.** A new generator, `experiments/campaign4/ws3d/data3d.py`, writes 600 test items,
200 per split. It reuses WS2's businesses A, B and C, their catalogs, system prompts, the WS2
split of trained and held-out SKUs, concepts, verbs and mention forms, all read from the
committed WS2 data and generator. New in WS3d:
- three new e-mail templates and eight new customer names, used in no earlier data (WS2,
  WS2b, Campaign III, study 1);
- a new seed; every order reference is new.

| Split | Items | SKUs |
|---|---|---|
| `test_seen` | 200 (100 each for A and B) | random training SKUs |
| `test_unseen_sku` | 200 (100 each for A and B) | the 12 held-out SKUs per business, cycled |
| `test_unseen_biz` | 200 (business C) | C's 36 SKUs, cycled |

Disjointness (templates, names, order references) and the WS2 invariants (no catalog code
in any e-mail; unseen-SKU items use no training SKU) are asserted in code. The WS2
`train`, `calibrate` and `probes` files are copied unchanged into the WS3d data directory,
because the 2-shot arm draws its examples from `train`. The data is written once and pinned
by sha256 before any model output on it exists.

**Arms** (the WS3c harness unchanged, bf16, fresh process each, in sequence):

| Arm | What it is |
|---|---|
| `L-LR-bf16-s0` | the configuration of record |
| `L-LR-bf16-s1`, `-s2` | the other 1.5B adapter seeds (secondary) |
| `L-R-bf16` | 1.5B, 2-shot retrieval prompt (WS3's selected shots) |
| `S-LR-bf16-s0` | 0.5B adapter, merged, bf16 |

Adapters are verified against their recorded digests before use.

**Primary outcome (K1), fixed now.** Pooled exact-match accuracy of `L-LR-bf16-s0` on the 600
items, with its Wilson 95% interval:
- **"Meets the 0.90 floor on fresh items (confirmed)"** if the lower bound is ≥ 0.90.
- **"Consistent with the 0.90 floor, not confirmed"** if the point estimate is ≥ 0.90 but the
  lower bound is below 0.90.
- **"Below the 0.90 floor on fresh items"** if the point estimate is below 0.90. The owner is
  told that the configuration of record does not meet the stated requirement on fresh data.

**Confirmatory comparisons.** Exact two-sided McNemar on the 600 paired items, Holm over two:
- **K2**: `L-LR-bf16-s0` vs `L-R-bf16`. Does the adapter beat the prompted 1.5B model? WS3c's H1
  had 3 vs 0 on 180 items; 600 items give more power.
- **K3**: `L-LR-bf16-s0` vs `S-LR-bf16-s0`. Does WS3c's H2 (1.5B adapter better than 0.5B
  adapter) replicate?

A significant result is claimed in its direction; a non-significant one is "not
distinguished", never "equivalent".

**Decision re-check (secondary).** The A11 rule is re-applied on the fresh items at the owner's
0.90 floor:
- reference `L-R-bf16`, which matched `L-R` fp32 on every WS3c item verdict; `L-R` fp32 is not
  re-run;
- candidates `S-LR-bf16-s0`, `L-LR-bf16-s0`;
- Holm over the two candidate comparisons, 15% speed tie band, ties to lower resident memory.

If no candidate qualifies, the report says that no tested configuration meets the owner's
floor on fresh items.

**Secondary:** per-split accuracy; seeds 1 and 2 against the floor; error types for the SKU
field; per-query time and memory.

**Smoke run.** Before the freeze, a smoke run may use `WS2_SMOKE` slices of the **WS2** data
(seen) with the 0.5B model standing in for 1.5B. It never reads the WS3d data. Any smoke
output that is seen will be disclosed.

**Cost estimate.** About 3,000 generations in bf16: about 0.4–1.2 s per item, so roughly 45–60
minutes on 4 CPU threads.

### A13 — 2026-12-21: WS3e — does fixing retrieval lift the configuration of record to the 0.90 floor? (registered before any WS3e code, data or output)

**Why.** In WS3d (A12) the configuration of record (`L-LR-bf16-s0`) scored 481/600 = 0.80 on
fresh items, below the owner's 0.90 floor. An exploratory analysis after the results found:
- for 100 of the 600 items, the BM25 top-3 rows in the prompt did not contain the gold SKU's
  row;
- the configuration of record got all 100 of them wrong, and 481/500 of the rest right.

The owner chose a retrieval follow-up. Inspection of the WS3d misses (seen data, after the
results) shows a likely cause: plural mentions ("Ember compasses") do not match the singular
catalog token ("compass"). BM25 then matches only the product family word ("Ember"), which
ties six rows, and the top 3 of the tie is arbitrary. On the WS3d items, recall of the gold row
was 500/600 at k = 3, 564/600 at k = 5 and 600/600 at k = 8. **Both fixes below were designed
by looking at WS3d. They are therefore tested on new items only.** WS3d is used for nothing in
WS3e.

**Retrievers (fixed now).** All use the WS2 BM25 (k1 = 1.5, b = 0.75) over the same
per-business index of "product: sku" rows; only the stated change differs.
- `k3`: unchanged WS2/WS3d retrieval, top 3 (control).
- `norm-k3`: top 3, with each token normalized on both the catalog and the query side: a token
  ending in "es" whose remainder ends in "ch", "sh", "s" or "x" loses "es"; otherwise a token
  ending in "s" but not "ss" loses "s". Nothing else changes.
- `k8`: unchanged tokens, top 8.

Limitation, stated now: `norm-k3` exactly inverts the generator's own plural rule
(`ws2/data.py: mention`). Real e-mails contain irregular plurals, typos and synonyms that it
does not handle. A positive result shows the mechanism, not real-world robustness.

**Arms.** No training. Adapters are the WS3c 1.5B seed-0 adapter and are verified against
their digests before use. Each arm runs in a fresh process.

| Arm | Model | Retriever |
|---|---|---|
| `RC` | configuration of record (1.5B + WS3c seed-0 adapter, merged, bf16, zero-shot) | `k3` |
| `RN` | configuration of record | `norm-k3` |
| `R8` | configuration of record | `k8` |
| `PN` | 1.5B prompt, bf16, WS3's 2 shots (WS3d's `L-R-bf16`) | `norm-k3` |

**Data (fixed now).** `experiments/campaign4/ws3e/data3e.py`, seed 5209. It follows WS3d's
generator: WS2 businesses, catalogs, training data and SKU split, and `mention()` unchanged, so
the plural rate is the same. It writes 600 new items (200 per split) with:
- three new templates, none used before, in which the quantity is its own word;
- eight new customer names not in any earlier generator;
- order references not used before.

The generator asserts all of this. The data is committed and pinned by sha256 before any
model sees it.

**Primary outcomes (fixed now).**
- **F1:** `RN` vs `RC`; **F2:** `R8` vs `RC`. Exact two-sided McNemar on the 600 paired items,
  Holm over the two. A significant result is claimed in its direction; a non-significant one
  is "not distinguished", never "equivalent".
- **Floor verdicts** for `RN` and `R8`, each reported, using A12's three tiers with the Wilson
  95% interval against 0.90:
  - "meets the 0.90 floor on fresh items (confirmed)";
  - "consistent with the 0.90 floor, not confirmed";
  - "below the 0.90 floor on fresh items".
  No arm is selected for the verdict.
- **Outcome rule.** If either arm reaches "meets" or "consistent", it is reported to the owner
  as a candidate change to the configuration of record. **The agent does not change the
  configuration of record either way.** If both are below, that is reported.

**Secondary.**
- `RC` against the floor: does WS3d's 0.80 replicate on new items?
- `RN` vs `R8`, uncorrected.
- Gold-row recall per retriever, k and split, computed without any model.
- Accuracy conditional on whether the gold row was retrieved.
- SKU-field error types, per-split accuracy, per-query time and memory.
- The A11 rule at 0.90 with reference `PN` and candidates `RN` and `R8`: Holm over the two,
  15% speed tie band, ties go to lower resident memory.

**Smoke run.** Before the freeze, a smoke run may use the first 9 items of the **WS2** test data
(seen), with the 0.5B model and adapter standing in for the 1.5B. It never reads the WS3e
data. Any smoke output that is seen will be disclosed.

**Cost estimate.** 2,400 generations: about 1.3 s per item for the adapter arms (more at k = 8)
and 2 s for `PN`, so about 75–90 minutes on 4 CPU threads.

### A14 — 2026-12-21: WS3f — does the plural-fixed retrieval hold on messier text? (registered before any WS3f code, data or output)

**Why.** In WS3e (A13), plural-normalized retrieval (`norm-k3`) lifted the configuration of
record to 598/600 = 0.997 on new items. That fix exactly reverses the generator's own plural
rule. The owner asked for a test on messier, more realistic text before adopting it.

**What this is and is not.** No real customer e-mails are available to this project, and none
will be invented and presented as real. WS3f uses **synthetic e-mails with realistic kinds of
noise**, written by a process that `norm-k3` was not designed around. A pass here is still not
evidence about real traffic. That needs owner-supplied, consented e-mails and a separate
amendment.

**Data (fixed now).** `experiments/campaign4/ws3f/data3f.py`, seed 6311. WS2 businesses,
catalogs, training data and SKU split are unchanged. WS3e's three templates and eight names
are reused, and order references are new. There are 600 items: 5 perturbation types × 120,
each with 40 items per split. The product mention is first drawn with `mention()` as before,
then perturbed:
- **`typo_noun`**: one edit in the product noun at an interior position (delete, swap adjacent
  letters, or substitute a random lowercase letter). For a two-word noun, the edit is in one
  of its words. The result must differ from every catalog token.
- **`typo_family`**: the same kind of edit in the family word (e.g. "Embr compass").
- **`synonym`**: the noun is replaced by a fixed synonym. These are listed now:
  - Halvorsen Outdoor: backpack→rucksack, compass→orienteering tool, hammock→hanging bed,
    lantern→lamp, stove→burner, tent→shelter.
  - Brightwell Kitchens: colander→strainer, grater→zester, ladle→soup spoon,
    skillet→frying pan, teapot→tea kettle, whisk→beater.
  - Lumen Office Co: binder→ring folder, desk lamp→table light, monitor stand→screen riser,
    notebook→notepad, shredder→paper destroyer, stapler→staple gun.
  The synonym is pluralized with the same rule when the mention was plural.
- **`format`**: one of these forms, drawn uniformly:
  - possessive ("Ember compass's");
  - all caps with "!!" ("EMBER COMPASSES!!");
  - word order changed ("compasses from the Ember range");
  - family and noun joined without a space ("EmberCompass").
- **`distractor`**: the mention is followed by ", not the {other family} {same noun}". The
  other family is drawn from the same business; the expected SKU is the first product's.

The generator asserts the type and split counts, new order references, and that no SKU code
appears in an e-mail. The data is committed and pinned by sha256 before any model sees it.

**Retrievers.** These are the WS3e retrievers `k3`, `norm-k3` and `k8`, plus one new retriever
designed now, before any WS3f data exists:
- **`tri-k3`**: BM25 (k1 = 1.5, b = 0.75) over character 3-gram bags. Text is lowercased and
  split into [a-z0-9]+ tokens, which get A13's plural rule and the boundary marks "#tok#". It
  returns the top 3 "product: sku" rows; the index is the same per-business catalog.

**Arms.** No training. The adapter is WS3c's seed-0 adapter, verified against its digest.

| Arm | Model | Retriever |
|---|---|---|
| `RC` | configuration of record (1.5B + WS3c seed-0 adapter, merged, bf16, zero-shot) | `k3` |
| `RN` | configuration of record | `norm-k3` (the candidate from WS3e) |
| `R8` | configuration of record | `k8` |
| `RG` | configuration of record | `tri-k3` |
| `PN` | 1.5B prompt, bf16, WS3's 2 shots | `norm-k3` |

**Primary outcomes (fixed now).**
- **G1:** the A12 three-tier floor verdict for `RN` on all 600 items, with the Wilson 95%
  interval against 0.90. This answers the owner's question.
- **G2:** `RN` vs `RC`; **G3:** `RG` vs `RN`. Exact two-sided McNemar on the 600 paired items,
  Holm over the two. A non-significant result is "not distinguished", never "equivalent".
- **Outcome rule.**
  - If G1 is "meets" or "consistent", `RN` is reported to the owner as holding on messier
    synthetic text.
  - If G1 is "below", the report names the perturbation types that fail.
  - If `RG` is significantly better than `RN` and reaches at least "consistent", `RG` is
    reported as an alternative candidate.
  - The agent changes nothing in the configuration of record.

**Secondary.**
- Per-type accuracy with Wilson intervals for every arm (descriptive, not tests).
- Floor verdicts for `R8`, `RG` and `PN`.
- `RN` vs `PN`, uncorrected.
- Gold-row recall per retriever and type, without any model.
- Accuracy conditional on retrieval.
- SKU-field error types and cost.
- The A11 rule at 0.90 with reference `PN` and candidates `RN`, `R8` and `RG`: Holm over
  three, 15% speed tie band, ties go to lower resident memory.

**Smoke run.** Before the freeze, a smoke run may use the first 9 items of the **WS2** test data
(seen), with the 0.5B model and stand-in adapter. It never reads the WS3f data. Seen output
will be disclosed.

**Cost estimate.** 3,000 generations, about 1.2–1.6 s each, so roughly 65–80 minutes on CPU.

### A15 — 2026-12-21: WS3g — synonym-robust, bilingual retrieval with an oracle baseline (registered before any WS3g lexicon, data, code or output)

**Why.** In WS3f (A14) the best retriever, character trigrams (`tri-k3`), reached 0.885 on noisy
synthetic mentions, below the owner's 0.90 floor. Synonyms were the main failure: 57/120, and
the model was often wrong even when the gold row was in the prompt. The owner asked for:
- a comparison of trigrams + catalog aliases, multilingual embedding retrieval, hybrid
  lexical + semantic retrieval, and hybrid retrieval with reranking;
- Greek and English requests;
- independently prepared, unseen synonyms;
- ambiguous requests;
- an oracle-retrieval baseline, to separate model errors from retrieval errors.

**Fixed by the owner.**
- The 0.90 accuracy floor is unchanged.
- The configuration of record is unchanged: Qwen2.5-1.5B-Instruct + the WS3c seed-0 adapter,
  merged, bf16, zero-shot.
- **No model is fine-tuned in WS3g.** The embedding and reranking models are used off the
  shelf.

**Order of work (fixed now).** Each step is committed before the next.
1. This amendment.
2. **Alias lexicon** (`experiments/campaign4/ws3g/aliases.json`): English and Greek aliases for
   each of the 18 catalog nouns, as a merchant would list them. It is written by a fresh
   subagent that is given only the catalog nouns and this task. At this point no test lexicon
   exists anywhere.
3. **Test lexicon** (`experiments/campaign4/ws3g/test_lexicon.json`), written by a second fresh
   subagent. It is told to use no tools and read no file, and is given only:
   - the catalog nouns;
   - the WS3f synonym list, which it must avoid;
   - this task.
   For each noun it writes two unseen English synonyms and two Greek terms (a standard
   translation and a colloquial or alternative term), each with singular and plural forms.
   It also writes three Greek request templates and Greek verb phrases for return, exchange
   and reorder.
4. Data generation, then code, smoke run, freeze and full run, as in earlier amendments.

**What "independent" means here.** Both lexicons come from fresh subagents of the same model
family as the experimenter, not from people. The alias author never sees the test lexicon,
because it does not exist yet. The test author is instructed to use no tools; its reported
tool use is recorded. No Greek text is reviewed by a native speaker. That review is a human
step this project cannot do itself, so the Greek results are provisional until it happens.
Test terms are **not** filtered against the aliases: overlap is natural coverage, and it is
reported.

**Data (fixed now).** `experiments/campaign4/ws3g/data3g.py`, seed 7417. WS2 businesses,
catalogs, training data and SKU split are unchanged. Order references are new; customer names
and English templates are WS3e's. There are 720 items, each type split evenly over seen,
unseen-SKU and unseen-business:
- **`en_syn`** (240): English templates; mention = family word + a test-lexicon English
  synonym (its own plural form when the quantity is above 1, with probability 1/2).
- **`el`** (240): the Greek templates and verbs from the test lexicon; mention = family word
  (Latin script, as on the catalog) + a test-lexicon Greek term. The quantity is a digit (70%)
  or a Greek number word (30%).
- **`en_noise`** (120): WS3f's `typo_noun`, `typo_family` and `format` perturbations, drawn
  uniformly. This is a control for regressions on non-synonym noise.
- **`ambiguous`** (120): English templates, 40 of each kind:
  - noun only ("the compass" / "compasses");
  - family only ("the Ember item" / "items");
  - two families ("the Ember or Polar compass").
  No single SKU is correct.

**Primary accuracy** is pooled over the 600 unambiguous items (`en_syn`, `el`, `en_noise`).
Scoring is unchanged (WS2 exact match). Ambiguous items are scored separately: the outcome is
whether the system **committed to a catalog code**. The current schema has no way to abstain,
so this measures the risk of a silent wrong pick, not correctness.

**Retrievers (fixed now).** Every arm puts the same canonical "product: sku" rows in the prompt,
3 of them. Only which rows are chosen differs.
- **`T`** (control): WS3f `tri-k3`, unchanged. Its [a-z0-9] tokenizer ignores Greek letters.
- **`TA`**: trigram BM25 (k1 = 1.5, b = 0.75). Each row's index text is "product: sku"
  followed by all its English and Greek aliases. Text is:
  - Unicode-normalized (NFD) with combining marks removed;
  - case-folded, with "ς" mapped to "σ";
  - split into \w+ tokens, each given A13's plural rule and "#tok#" boundary marks.
  Queries are processed the same way.
- **`E`**: `intfloat/multilingual-e5-small` at revision
  `614241f622f53c4eeff9890bdc4f31cfecc418b3` (MIT). Queries are "query: " + e-mail; passages
  are "passage: " + product name, with no SKU and no aliases. Embeddings are mean-pooled and
  L2-normalized. The top 3 by cosine similarity are kept.
- **`H`**: reciprocal-rank fusion of the full `TA` and `E` rankings over the business's 36
  rows, score Σ 1/(60 + rank). Top 3; ties go to catalog order.
- **`HR`**: the top 10 rows of `H`, re-scored by `BAAI/bge-reranker-v2-m3` at revision
  `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e` (Apache-2.0), on the pair (e-mail, product name
  + " (" + aliases joined by ", " + ")"). Top 3 by reranker score.
- **`O`** (oracle baseline): the gold row plus the two highest-ranked non-gold rows of `H`,
  with the gold row's position drawn uniformly from 1–3 by a seed derived from the item id.
  Ambiguous items have no gold row, so `O` uses `H`'s top 3 for them.

**Arms.** Six arms, all using the configuration of record with zero-shot prompts, one per
retriever: `T`, `TA`, `E`, `H`, `HR`, `O`. The adapter is verified against its digest. The
embedding and reranker files are pinned by revision, and their digests are recorded.

**Primary outcomes (fixed now).**
- **Floor verdicts** (A12's three tiers, Wilson 95% against 0.90, on the 600 unambiguous
  items) for `TA`, `E`, `H` and `HR`, each reported, none selected. `O` is reported as the
  ceiling set by the model.
- **Comparisons:** `TA` vs `T`, `E` vs `T`, `H` vs `T`, `HR` vs `T`, and `HR` vs `H` (does
  reranking help?). Exact two-sided McNemar on paired items, Holm over the five. A
  non-significant result is "not distinguished".
- **Error decomposition against `O`**, for each arm:
  - *model errors*: wrong under `O`, where retrieval is perfect;
  - *retrieval errors*: right under `O` but wrong in the arm;
  - the remainder.
  If `O` itself is below 0.90, the report states that retrieval alone cannot bring this
  model to the floor on these items.
- **Outcome rule.** Any arm whose point estimate reaches 0.90 is reported to the owner as a
  candidate retriever. The configuration of record is not changed by the agent, and no
  fine-tuning follows from this study.

**Secondary.**
- Per-type (`en_syn`, `el`, `en_noise`) and per-language accuracy with Wilson intervals for
  every arm.
- Gold-row recall at 3 per retriever and type, without the language model.
- For `en_syn` and `el`: accuracy on items whose test term matches an alias of the gold
  product after the `TA` normalization, versus items whose term does not.
- Ambiguous items: committed-code rate per arm and per kind.
- SKU-field error types.
- Retrieval time per query (embedding, reranking) separately from generation time.
- Memory.

**Smoke run.** Before the freeze, a smoke run may use the first 9 items of the WS2 test data
(seen) with the 0.5B model and stand-in adapter. It may load the embedding and reranker
models. It never reads WS3g data. Seen output will be disclosed.

**Cost estimate.** 4,320 generations at about 1.2–1.6 s each, so roughly 90–115 minutes, plus
about 10 minutes of reranking on CPU.

### A16 — 2026-12-22: WS3h — abstain and clarify on unclear requests (registered before any WS3h lexicon, data, code or output)

**Why.** In WS3g (A15) every arm committed to a catalog code on 120/120 ambiguous requests. The
owner asked for a way to say that a request is unclear and ask back.

**Unchanged.** The 0.90 accuracy floor, the configuration of record, and no fine-tuning. Fitting a
gate's one or two thresholds is calibration, not model training.

**Seen before registration.** WS3g data and outputs, including the `TA` score margin by item type
(clear, correct items: 10th percentile 0.098; ambiguous kinds: median 0.06–0.10). WS3g is the
calibration set. It is not used for any claim here.

**Base system for every arm.** WS3g's best retriever `TA` (top 3) and the configuration of record,
unless stated. A *clarification* replaces the product code with "unclear" and asks a question.

| Arm | Rule for asking instead of answering |
|---|---|
| `N` | none (reference) |
| `V` | the emitted code is not in that shop's catalog |
| `M` | margin: (s1 − s2)/s1 of the `TA` scores is below τ |
| `S` | slots: the e-mail does not name exactly one product family and one product noun |
| `L` | model confidence: the lowest token probability inside the emitted code is below τ |
| `C` | `S` or `L` or `V` |
| `P` | prompt: the system prompt also says to use null for the code when the request does not identify exactly one product |
| `F` | prompt with examples: base 1.5B (no adapter), bf16, `P`'s instruction, WS3's 2 examples plus 2 unclear ones with null (one noun-only, one two-family), built from the same shop's training rows. Shop C has no training rows, so no examples, as in WS3 |

**`S`, precisely.** Similarity of two strings is the Dice coefficient of their WS3g Unicode
trigram sets. Family similarity is the best over the e-mail's words; a word that starts with a
family name and is longer counts as a match of 1. Noun similarity is the best over the noun and
its aliases and all windows of 1–4 words. Ask if: the best family is below τf; or the
second-best family is at least τf; or the best noun is below τn; or two nouns tie for best.

**Calibration (fixed now), on WS3g only** (600 clear, 120 ambiguous): choose the threshold(s) that
ask on the most ambiguous items while asking on at most 10% of clear items (5% each for `S` and
`L` inside `C`). Ties: fewer clear items asked, then the lower threshold. Grids: τ for `M`
0–0.400 by 0.005; `S` 0.30–0.90 by 0.05 for each; `L` 0–1 by 0.01. Thresholds are committed
before the test run.

**Test data (fixed now).** `experiments/campaign4/ws3h/data3h.py`, seed 8521: 720 new synthetic
items, spread evenly over the three splits.
- **Clear (420):** `en_plain` 60, `en_syn` 120, `en_noise` 60, `distractor` 60 ("X, not the Y"),
  `el` 120.
- **Unclear (300):** five kinds × 60, half English and half Greek. Seen kinds: `noun_only`,
  `family_only`, `two_family`. **Kinds not used in calibration:** `no_product` ("the thing I bought
  last month") and `unknown_family` (a real noun with a family no shop sells).

A third fresh subagent, told to use no tools, writes a new lexicon: English synonyms outside the
WS3f and WS3g lists, Greek terms, English and Greek templates, vague phrases, unsold family names
and the wording of the question. It is not shown the aliases or the gates.

`distractor` is a known hazard for `S`, which sees two families. It is included for that reason and
no negation rule is added.

**Outcomes, on the product code only** (action and quantity do not affect whether to ask):
- clear item: right code / **silent wrong code** / asked needlessly;
- unclear item: asked / **silent guess**.
An output counts as asking if the code is null, missing, empty, "unclear", "unknown" or "n/a", or
there is no JSON. Any other string is a commitment, even if it is not a real code.

**Primary.**
- *Right decision* = right code on a clear item, or asking on an unclear one. Each of the seven
  arms vs `N`: exact McNemar on 720 items, Holm over seven. This composite depends on the 420/300
  mix, so its parts are always reported next to it.
- *Working criterion* for a usable gate: asks on ≥ 0.90 of unclear items **and** on ≤ 0.10 of
  clear items. "Met (confirmed)" needs both Wilson 95% bounds on the right side; "met on the
  point estimates" needs both estimates. This is a research criterion chosen by the agent, not an
  owner requirement.

**The 0.90 floor is not redefined.** Exact-match accuracy on the 420 clear items is reported with an
asked item counted as not correct. Accuracy among answered items is reported beside its coverage
and is never presented as meeting the floor.

**Secondary.** Results by kind, language, and seen vs unseen kind; silent wrong codes per 100
requests; and the clarifying question's candidate list. That list is built from `S`'s slots for
every arm (families at or above τf, or all; nouns at or above τn, or all). It is scored on the
three seen kinds: does it hold every true candidate, and how long is it?

**Outcome rule.** Gates meeting the criterion are reported to the owner as options. The agent changes
no configuration.

**Smoke.** The first 9 WS2 test items with the 0.5B stand-in. It never reads WS3h data.
**Cost.** Three generation passes (`N`; `P`; `F`) and one scoring pass: about 80 minutes.

**Correction A16.1 (2026-12-22, before any model output for WS3h, including confidences).** The 5%
share for `S` inside `C` cannot be met: a model-free check on WS3g shows that `S` asks on at least
47/600 = 7.8% of clear items at every grid point. `C` is therefore calibrated jointly: τf, τn and
its own τ for `L` are chosen together so that the *combined* rule asks on the most ambiguous
WS3g items while asking on at most 10% of clear ones, with the same grids and tie-breaks. `M` and
`S` calibrate as registered (`M` τ = 0.07: 57/600 clear and 62/120 ambiguous asked; `S` 0.40/0.40:
54/600 and 104/120). Those are calibration figures, not results. In the smoke run only, the cap is
lifted, because nine items cannot satisfy it.

**Correction A16.2 (2026-12-22, after the WS3g calibration scores, before any WS3h item reached a
model).** The joint cap of A16.1 cannot be met either: `S or V` asks on at least 74/600 clear WS3g items.
`V` contributes 35 of them, all answers whose code does not exist, so asking there never loses a right
answer. For `C`, the 10% cap therefore applies to `S or L`, and `V` is added after the thresholds are
chosen. **The test criterion is not relaxed:** it still counts every item `C` asks on, so `C` may
well fail its ≤ 0.10 half.

### A17 — 2026-12-22: WS3i — a cleaner oracle for WS3g (registered before any WS3i code or output)

**Why.** WS3g's oracle `O` scored below `TA`, so it was not a ceiling and could not separate model
errors from retrieval errors. The explanation given (harder distractors) was exploratory.

**Data.** WS3g's 600 unambiguous items, **already seen**, so that arms pair item by item with WS3g's
stored `TA` and `O`. This is a diagnosis of a known result, not a fresh-item test, and nothing is
tuned.

**Arms** (configuration of record; only the prompt's rows differ):

| Arm | Rows in the prompt |
|---|---|
| `OG` | the gold row alone |
| `OA` | `TA`'s own top 3; if the gold row is missing it replaces the third |
| `OS` | the same rows as `OA`, in an order shuffled by a seed from the item id |

**Primary.**
- **Ceilings:** exact-match accuracy of `OG` and `OA` with A12's three-tier wording against 0.90.
  `OG` is the most any retriever could give this model on these items under this prompt.
- **Mechanism, on the product code:** `OG` vs `OA` (cost of any rivals), `OA` vs `OS` (cost of losing
  the order), `OS` vs `O` (`TA`'s rivals vs the hybrid's, both in random order). Exact McNemar, Holm
  over three. WS3g's explanation predicts `OS` better than `O`; if `OA` beats `OS` and `OS` does not
  beat `O`, the explanation was wrong and will be corrected.

**Secondary.** A decomposition of `TA`'s errors: retrieval (right under `OA`), choosing among rivals
(wrong under `OA`, right under `OG`), and extraction (wrong under `OG`), by type and by field.

**Outcome rule.** Descriptive. No configuration changes and no fine-tuning.
**Smoke.** As in A16. **Cost.** 1,800 generations, about 45 minutes, after WS3h finishes.

### A18 — 2026-12-22: Greek language review by a fluent person (registered before any review exists)

**Why.** All Greek in WS3g and WS3h (terms, verbs, templates, vague phrases, questions) was written by
a language model and read by no fluent person. Until this review is done, every Greek result is
marked **unreviewed**.

**Who.** One or more people fluent in Greek, found by the owner. An agent may not fill in, guess,
pre-fill or complete any answer.

**Packet.** `experiments/campaign4/greek_review/` builds one CSV. It is blind: the reviewer says which
product or action a text means, chosen from a list, and does not see the intended meaning. Each row
also asks whether the Greek is natural, with room for a correction. It covers every Greek term in the
catalog aliases and both test lexicons, every verb, template, vague phrase and question, and 36
complete test e-mails (18 from each study, three per verb, drawn with seed 9137).

**Rules, fixed now.**
- A term, verb or phrase is **confirmed** if the reviewer's meaning equals the intended one. "Not
  natural" alone is reported but does not reject it.
- A test item is **rejected** if its term, verb or template is not confirmed. A rejected template is one
  marked not understandable.
- Greek results are then reported twice: as published, and without rejected items. The published numbers
  are never replaced.
- If over 10% of a study's Greek items are rejected, its Greek results stay unreviewed and a corrected
  lexicon needs a new registered run.
- With two or more reviewers, agreement is reported and any disagreement counts as not confirmed.

### A19 — 2026-12-22: WS3j — consented real customer e-mails (registered before any real e-mail exists here)

**Why.** Every item so far is synthetic. Only real e-mails can show whether these numbers carry over.
**Status: blocked until the owner supplies the data.** An agent may not write, simulate or label e-mails
for this study, and synthetic text may not stand in for them.

**What the owner supplies**, as three CSV files (blank templates in `experiments/campaign4/real_email/`):
- `consent.csv`: for each consent, how and when it was given, that it covers testing an automated
  system, and whether it was withdrawn;
- `catalog.csv`: the shop's real product names and codes;
- `emails.csv`: the e-mail text with personal details already removed, its consent id, and the right
  answers (order, product code or `unclear`, quantity, action) **written by a person**. A second person
  labels at least 20% without seeing the first person's labels.

**Privacy, fixed now.**
- The files stay in a git-ignored `private/` folder. E-mail text, labels and per-item outputs are never
  committed. Only counts, rates and sha256 digests are.
- Nothing is used for training or stored in weights, retrieval stores or aliases.
- Models run locally on the machine that holds the files; no e-mail text goes to an outside service.
  Uploading the files to this cloud session is itself a transfer, and an agent that opens them would
  read them. The default is that the owner runs the checker and the study on their own computer.
- The checker (`intake.py`) must pass first. It refuses missing or withdrawn consent, a folder git could
  commit, and text that still looks like it holds an e-mail address, phone number, card number, IBAN or
  link. It prints row ids and pattern names, never the text. Names and postal addresses cannot be
  detected reliably, so a person must confirm for each row that they were removed.
- If a consent is withdrawn, its rows are deleted and the counts are recomputed.

**Design, fixed now.**
- In scope: requests to return, exchange or reorder one product. The rest are labelled `other` and only
  counted, so the in-scope share is reported.
- At least 200 in-scope, clear e-mails for a verdict; fewer is a pilot with no verdict. For scale:
  confirming the 0.90 floor (Wilson lower bound) takes 189 of 200 or 372 of 400 right.
- Arms: the configuration of record unchanged (BM25), WS3g's `TA`, and `TA` with the WS3h rules that met
  A16's criterion (if none did, the one with the most right decisions). WS3h thresholds are not re-tuned.
- Aliases for the real catalog are written from the catalog alone and frozen before the e-mails are run.
- Primary: exact match on clear in-scope e-mails against the 0.90 floor with A12's three tiers. Secondary:
  A16's outcomes, results by language, and the two labellers' agreement.
- The runner is written, frozen and tested on synthetic items once the catalog's format is known, before
  any real e-mail is run.

### A20 — 2026-12-22: WS3k — a corrected ask-back rule (registered before any WS3k lexicon, data, code or output)

**Why.** In WS3h (A16) no method met the working criterion. The slot rule `S` read ordinary words as
product families ("number" as "Ember", "name" as "Sesame") and asked on every "X, not the Y" request. The
owner approved registering a follow-up.

**Unchanged.** The 0.90 accuracy floor, the configuration of record, and no fine-tuning.

**Seen before registration (this is design data, not evidence).** The rule below was drafted from WS3h's
failures and tried, without a model, on WS3g and WS3h, both already seen. It asked on 116/120 unclear and
52/600 clear WS3g items, and on 293/300 unclear and 30/420 clear WS3h items. On WS3h without the negation
step it asked on 90/420 clear items. These numbers are optimistic, because the rule was written after
reading those items. The catalog lookup (`K`) was right on 371/420 clear WS3h items, vs 346/420 for the
model that never asks.

**The rule `S2`, precisely.** Text is folded as in WS3g (NFD, marks removed, casefold).
1. *Negation.* Remove each span that starts at "not", "instead of", "rather than", "όχι" or "αντί για"
   (whole words) and runs to the next `. , ; : ! ?`, bracket or line end.
2. *Family.* If any word equals or starts with a family name, the families found are those. Only if there
   are none: families within Damerau–Levenshtein distance 1 (adjacent swaps count as one) of a word.
3. *Noun.* WS3h's noun similarity (best trigram Dice over the noun and its aliases, windows of 1–4
   words), after dropping the words matched as a family.
4. **Ask** unless exactly one family was found, the best noun is at least τn, and no other noun ties it.

**τn = 0.40, fixed now.** A16's calibration rule (most unclear items asked, at most 10% of clear) gives this
on WS3g and WS3h pooled, over the grid 0.30–0.70 by 0.05: 82/1,020 clear and 409/420 unclear asked. At
0.45 it is 110/1,020, over the cap. It is not re-tuned.

| Arm | Rule | Role |
|---|---|---|
| `N` | never asks | reference |
| `S` | WS3h's slot rule, thresholds 0.40/0.40 unchanged | reference |
| `S2` | the rule above | **primary** |
| `S2V` | `S2`, or the emitted code is not in the catalog | secondary |
| `S2-neg` | `S2` without step 1 | ablation |
| `S2-fam` | `S2` with `S`'s family matching in step 2 | ablation |
| `K` | `S2`; when it does not ask, the code is looked up in the catalog from the family and noun it found, and the other fields stay the model's | secondary |

All arms use `TA` (top 3) and the configuration of record, and are computed from **one** generation pass
(`N`'s). `K` was added because the lookup costs nothing extra. It would be a different system design, not a
retriever.

**Test data (fixed now).** `experiments/campaign4/ws3k/data3k.py`, seed 9463: 1,200 new synthetic items,
spread evenly over the three splits.
- **Clear (720):** `en_plain` 120, `en_syn` 180, `en_noise` 120, `distractor` 120 (60 English, 60 Greek), `el`
  180.
- **Unclear (480), half English and half Greek:** `noun_only`, `family_only`, `two_family`, `no_product`,
  `unknown_family` × 60 each; and two kinds in **no earlier study**: `two_noun` ("the Ember tent or lantern")
  × 90 and `negated_only` ("the other one, not the Ember tent") × 90.

**Independent wording.** `S2`'s cue list came from phrasing I had already seen, so testing it on the same
phrasing would be circular. A fourth fresh subagent, told to use no tools, writes a new lexicon: templates,
synonyms outside all earlier lists, Greek terms, verbs, vague phrases, unsold families, **at least eight
English and eight Greek ways to say "X and not Y"**, and wordings for the two new kinds. It is told what each
item type means, but not shown the rule, its cues, the aliases or WS3h's failures. It is asked for ordinary
e-mail wording and is not told that everyday words caused trouble. If its phrasing misses a cue, the rule fails
there and the cue list is not extended. The share of distractor items with a listed cue is reported.

**Outcomes** are A16's, on the product code: right code / silent wrong code / asked needlessly on clear
items; asked / silent guess on unclear ones.

**Primary (all on `S2`).**
1. *Working criterion*, unchanged from A16: asks on ≥ 0.90 of unclear **and** ≤ 0.10 of clear items. With
   Wilson 95% bounds, "met (confirmed)" needs at least 445/480 and at most 56/720. "Met on the point
   estimates" needs at least 432/480 and at most 72/720.
2. *Right decisions* vs `S` and vs `N`: exact McNemar on 1,200 items, Holm over the two. This composite
   depends on the 720/480 mix, so its parts are always reported next to it.

**Secondary.**
- Everything by item type and language, and separately for the two new kinds.
- The two ablations and `S2V`, descriptive.
- `K` vs `S2` on the right code for the clear items `S2` does not ask on: exact McNemar, uncorrected.
- Exact match on the 720 clear items against the 0.90 floor (A12's three tiers), for `N`, `S2` and `K`, an asked
  item counting as not correct. English and Greek are shown separately.
- The question's product list from `S2`'s slots, scored as in A16. For `two_noun` the true candidates are the
  two products. `negated_only` has no list.

**What this cannot show.** The rule assumes that products are named "family noun" and that the family is a
brand-like word. A shop with other names would need a different rule. All items are synthetic, the share of
unclear requests is chosen, and the Greek is unreviewed (A18; its packet does not cover this lexicon).

**Outcome rule.** If `S2` meets the criterion, it is reported to the owner as an option, and a further amendment
adds it to A19's arms before any real e-mail is run. If not, that is reported as it is, with no third rule
tuned on this data. The agent changes no configuration either way.

**Order of work.** Lexicon committed; then data, pinned by sha256; then code, tested on WS3h items and frozen;
then one run. **Smoke:** nine WS2 items with the 0.5B stand-in. **Cost:** 1,200 generations, about 40
minutes at WS3h's measured 1.8 s/query, on CPU.
