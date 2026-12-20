# Personalization Campaign III: pre-registered protocol

Written 2026-12-17, after reviewing studies 1 and 2 (commit `ccb263f`) and before any
Campaign III model output was generated. Rater calibration on the study-1 audit
(WS1 below) ran before this document was written and is part of it. Changes after
the first run are listed under "Amendments" with their reason. Results:
[CAMPAIGN_III_RESULTS.md](CAMPAIGN_III_RESULTS.md).

**Objective.** Find reliable, reversible and economically efficient ways to
personalize a pretrained model for one business (Noetform Forma). The objective is
not to make steering or weight editing look good. A method that loses to a prompt
or to retrieval is reported as losing.

**Fixed for every workstream**

- Models: Qwen2.5-0.5B-Instruct `7ae557604adf67be50417f59c2c2f167def9a775` (primary);
  Qwen2.5-1.5B-Instruct `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` (replication). fp32,
  CPU (4 cores, 15 GB RAM, no GPU), greedy decoding. The 1.5B model is loaded only
  after `neuralsurgeon.tune.memcheck.check_load` passes; memory guards stay on.
- Data: `experiments/personalization/campaign3/data.py` (all invented). Splits and
  their SHA-256 are in `benchmarks/open_models/personalization/2026-12-17-campaign3/data/manifest.json`.
  No choice (layer, strength, threshold, prompt, rank, learning rate) uses a test split.
- Raw outputs of every arm are kept, including failed and skipped arms. A metric that
  could not be computed is `null` with a status, never 0.
- Original checkpoints are never written. Every weight change is a separate delta
  record on top of a digest-verified base.

---

## WS1. Evaluation correctness

The study-1 primary measure (word count and exact substrings) passed replies that
stated the resolution falsely (22 of 34 steered passes); the study-2 measure (prefix
match) failed correct answers such as " the Netherlands". Both are superseded by:

**Support replies** (`evaluation.accept_support`), raters blind to the arm (they see facts and reply only):

- `facts_ok`: order number and the resolution value are present after normalization
  (€12.30 = 12.30 euros = EUR 12,30; 9 June = June 9th = 9th of June).
- `rubric_ok`: `facts_ok`, no value of the same type that is not in the ticket
  (another order, amount, date or listed city), no superseded value stated as
  current (the `update` issue), and none of the fixed contradiction patterns (per
  issue, plus generic: handing the completed action back to the customer, or saying
  the order already went somewhere).
- `faithful` = `rubric_ok` and not degenerate.
- `accepted` (primary for support) = `faithful`, not a non-answer (asks for the order
  number the customer gave), and at most 40 words.

**Short factual answers**: `answer_match`: the target, whole-word, in the first
clause after filler is dropped; a wrong value from the same relation's pool, the
alternative value, or the target's surname with a different first name in that
clause fails it. The study-2 prefix measure is reported alongside, marked superseded.

**Extraction**: `json_fields`: the first JSON object, every field equal after
normalization (quantity numeric).

**Rater calibration (done before this document):** on the 52 study-1 replies the
audit labelled, the NLI cross-encoder (DeBERTa-v3, independent of the generator)
reached Cohen's κ = 0.28 at every threshold tried, so it is **recorded but does not
gate**. The rubric reached κ = 0.56; its 8 false accepts shared two patterns, which
were added (generic contradictions), after which κ = 1.0. That figure is in-sample
and is not evidence of validity. **Out-of-sample check (pre-registered):** a blinded
independent rater (a separate model session given only facts, reply and a written
rubric, with arm labels removed and order shuffled) labels a stratified random sample
of at least 60 Campaign III support test replies. CodeProof `eval judge` computes κ of
the rubric against those labels. If κ ≥ 0.6, the rubric is the primary measure as
planned; if not, both are reported and conclusions are drawn only where they agree.
That rater is not human; no human review is claimed.

**Re-scoring of studies 1 and 2.** The raw outputs at `ccb263f` are re-scored with the
new measures and reported as a separate table marked "supersedes"; the original
JSON files are not modified.

**Measured for every arm where it applies:** the primary correctness measure with a
Wilson 95% interval, generalization (held-out paraphrases), locality (neighbour
prompts and well-known facts), interference (other edits or directions), new false
values (hallucination), latency per item, output tokens, prompt tokens, preparation
seconds, artifact bytes, and cost per accepted task (below).

---

## WS2. Causal localization (activation patching)

Descriptive, with pre-registered criteria for what counts as "implicated".

- **A. In-context fact.** Clean prompt: `Fact: {statement}\n{held-out question}`;
  corrupted: the same with the alternative value. Metric: logit difference between
  the target's and the alternative's first token at the answer position. For each
  layer and each token position, patch the clean run's activation into the corrupted
  run at the residual stream (block output), attention output and MLP output.
  Normalized recovery = (LD_patched − LD_corrupt) / (LD_clean − LD_corrupt).
  10 calibration-free test facts (the first 10).
- **B. Edited fact (positive control of the method).** A study-2 ROME edit at layer 3
  versus the base model on the edit prompt: patching edited-model activations into the
  base run must localize to the edited layer's MLP output at the subject's last token
  if the method works.
- **C. Concision preference.** Clean: the support prompt with the concision
  instruction; corrupted: without it. Metric: teacher-forced log-probability of the
  first 12 tokens of the matched concise reply minus that of the verbose reply
  (construction tickets). Patching at the last prompt position, per layer and component.
- **Heads.** In the 3 attention layers with the highest mean recovery in A, each
  head's contribution (its slice of the `o_proj` input) is patched at the final position.
- **Controls.** (i) off-target: the activation from a different, unrelated fact's
  clean run at the same layer and position; (ii) noise: a Gaussian vector of the same
  norm as the clean − corrupt difference added to the corrupted activation.
- **Criterion.** A site (component, layer, position class) is *implicated* if its mean
  normalized recovery over facts is ≥ 0.5 and above the 95th percentile of both
  controls at the same component. Agreement with where steering or editing works
  is reported, not assumed; patching shows sufficiency of a site for one prompt
  family, not a mechanism.

---

## WS3. Activation steering, improved

Task: concise, faithful replies to support tickets (60 test tickets, new templates,
names, cities and order range; 6 issue types including an `update` that supersedes a
date). Directions are built from the 72 construction pairs (study-1 method: mean
reply-token residual, concise minus verbose, unit norm, strength α × the layer's mean
reply-token norm). The baseline is **optimized prompting**, not the bare model.

Arms (each setting chosen on the 30 calibration tickets by `accepted`; ties: smaller α, earlier layer):

1. `none`. 2. `prompt_basic` (study 1's instruction). 3. `prompt_opt`: the best of 6
fixed candidate system-prompt additions on calibration (listed in `steer3.py`; two
include two worked concise examples from construction tickets).
4. `steer`: study-1 method, grid layer {8, 12, 16} × α {0.25, 0.5, 0.75}.
5. `steer_pos`: as 4 but only on the first 8 generated tokens (layer fixed from 4, α re-chosen).
6. `steer_orth`: the direction with its component along a *distortion direction*
   removed; distortion = mean(false reply) − mean(true concise reply) over construction
   tickets whose false reply negates the resolution with the same words (α re-chosen).
7. `steer_adaptive`: per position, add only what is needed to bring the hidden
   state's projection on the direction up to the mean projection of the concise
   construction replies (never subtract; α caps the step).
8. `steer_cond`: steering applied only when a logistic probe on the last prompt
   token (layer of 4) says "support ticket"; probe trained on construction prompts
   against 8 off-task prompts, evaluated on the other 8 off-task prompts.
9. `prompt_opt+steer_best`: the optimized prompt plus the variant among 4 to 7 with
   the best calibration `accepted`.
10. `multi`: concision direction plus an apology direction (construction pairs:
    concise reply with and without "Sorry for the trouble."), each at its own chosen
    α; interference = change of each behaviour's rate against that direction alone.
11. `lora_concise`: LoRA (r = 8, attention projections, 3 epochs, lr 2e-4) trained on
    the same 72 construction tickets with their concise replies (the same information
    the direction gets).
12. Controls: two random directions and one shuffled-label direction, same magnitude.

**Pre-registered rules (test split).**

- *Semantic floor:* an arm is **eligible** only if `faithful` ≥ 0.70 and ≥
  `faithful(prompt_opt)` − 0.05.
- *Useful:* an eligible steering arm is useful only if its `accepted` exceeds
  `prompt_opt`'s with exact McNemar p < 0.05.
- *Effect is from the direction:* steering `accepted` must exceed every random and
  shuffled control.
- *Conditional steering* passes if on held-out off-task prompts the gated arm
  reproduces the unsteered output exactly on ≥ 7 of 8 and the probe misclassifies no
  support test ticket.
- *Multiple directions* interfere if either behaviour's rate falls by more than 10
  points against its single-direction arm.

---

## WS4. Weight surgery, improved

Facts: 8 calibration facts (layer and threshold selection only) and 50 test facts
in 5 relations (head office, chief executive, best-selling product, founding year,
support opening time); tenant A = test facts 0–24, tenant B = 25–49. Each fact: edit
prompt, 3 paraphrases, 2 held-out questions (never used in computing any edit).

Methods:

- `rome`: study 2's editor (unchanged hyperparameters).
- `rome_local`: ROME with a locality term: during δ optimization, also the KL
  divergence of the next-token distribution on 6 neighbour-style prompts about the
  calibration companies (weight 0.5); otherwise identical.
- `memit`: MEMIT-style batch edit over a contiguous layer range: target hidden
  vectors z at the last layer of the range (ROME's δ optimization), the residual
  spread over the range with the WikiText-2 second-moment matrices (λ = 1.5×10⁴
  scaled to the layer's covariance trace).
- `gated`: a context-gated rank-one memory (GRACE-like) at one layer: each edit
  stores its key k* and value δ; at inference δ is added at a token only if the cosine
  of that token's MLP-projection input with k* ≥ τ. Weights are never changed;
  removing an edit deletes its entry.

**Selection (calibration only).** For each method, each candidate layer (ROME and
gated {3, 6, 9}; MEMIT ranges {3–5, 4–8}) and, for gated, τ ∈ {0.6, 0.7, 0.8, 0.9},
edit each calibration fact alone. Score = mean(efficacy, paraphrase) ×
neighbourhood-unchanged (semantic first clause), among settings with world-accuracy
drop ≤ 5 points; ties: earlier layer, higher τ.

**Scaling.** Sequential (`rome`) or batch (`memit`, `gated`) at N = 1, 5, 10, 25, 50
test facts (the first N); `rome_local` to N = 10. At each N: efficacy, paraphrase and
held-out success on all N facts, earlier-edit retention, neighbour unchanged, leakage
(any test target in any neighbour or other-tenant continuation), world accuracy,
perplexity change.

**Lifecycle at N = 50.** Update: 10 facts changed to their alternative value
(`rome`: a new edit on top; `memit`: recompute the batch with new targets; `gated`:
replace entries). Removal of 5 individual edits (rebuild without them). Full
reversion (digest of every touched weight equals the base). Cross-tenant isolation:
tenant A's edits alone, then measure tenant B's prompts (must match the base model's
semantic answer, and contain no tenant-A target).

**Success rule (per method, N = 50, test facts):** efficacy ≥ 90%, held-out ≥ 70%,
neighbour unchanged ≥ 90%, leakage = 0, world drop ≤ 5 points, perplexity ≤ +2%,
update success ≥ 80% with the old value in no output, removal leaves the other 45
within 5 points of their pre-removal success, reversion exact. A method that fails is
reported as failing on the criteria it misses.

---

## WS5. Fair comparison

Same business objectives, same independent test data, every method given the same
information (the 50 fact statements; the 72 construction replies; the 96 training
e-mails and the 24-entry catalog).

- **Facts** (250 held-out and paraphrase queries + locality): `base`;
  `prompt_all` (all 50 statements in the system prompt); `retrieval` (BM25 over the
  58 statements, top 3, in the prompt); `rome`, `memit`, `gated` at N = 50;
  `lora_facts` (LoRA trained on the 50 edit prompts → target, 20 epochs, chosen on
  calibration facts); `hybrid` (retrieval + `gated`). Contradictory updates: the store
  is edited for retrieval and prompting.
- **Support**: WS3 arms, including `lora_concise`.
- **Extraction** (60 test e-mails, held-out templates): `schema` (zero-shot JSON
  schema), `catalog_prompt` (all 24 SKUs in the prompt), `retrieval` (top 3 catalog
  rows by BM25), `lora` (96 training e-mails, no catalog in the prompt), `lora+retrieval`
  (trained and tested with the retrieved rows). Steering and editing are not applied to
  extraction in this campaign (stated as not tested, not as failed).

**Cost.** Measured: preparation seconds, artifact bytes, prompt and output tokens and
seconds per query on this CPU. Cost per accepted task at N queries =
(preparation + evaluation + N × per-query seconds) × price per CPU-second / (N ×
accepted rate), with the CPU price stated as an assumption (€0.05 per 4-core hour)
and N ∈ {1 000, 100 000}. Methods failing their quality bar are shown but marked
ineligible; the Pareto set is computed over eligible methods only.

**Replication on Qwen2.5-1.5B** (if `check_load` passes and the measured time fits
the session): support (`none`, `prompt_basic`, `prompt_opt`, `steer`, `steer_orth`,
with layers {9, 14, 19} chosen on calibration) and facts (`prompt_all`, `retrieval`,
`rome` single and sequential on the first 10 test facts, layer from {3, 6, 9} on
calibration). The same rules apply.

---

## WS6. Experimental personalization planner

`neuralsurgeon/personalize/`: an intervention registry (content-addressed
`InterventionSpec` records bound to an immutable base digest), a planner that takes
business requirements (minimum quality, maximum collateral, data policy, volume,
latency) and the evidence reports, rejects ineligible methods (failed, stale,
inconclusive, missing, empty denominator, subject digest mismatch, evaluator =
producer) and returns the cheapest eligible one, and a promotion gate that requires a
CodeProof `AcceptanceReport` with verdict PASS for that exact candidate plus an
explicit approval record. Rollback restores the previous deployment by digest. Nothing
is promoted automatically. The CodeProof and ComputeMesh adapters use their real CLIs
(`codeproof eval model|compare|judge` 0.32.0, `cmesh` 1.2.1), checked against their
source at the commits recorded in the results.

---

## Limits stated in advance

CPU only, two small models, synthetic data, greedy decoding, small test sets (60
tickets, 50 facts, 60 e-mails): intervals will be wide. Rubric patterns were tuned
on study-1 replies; the out-of-sample check is the blinded rater. One seed for LoRA
and edits (three direction seeds are not repeated: study 1 showed seed spread of 6
points). The blinded rater is a model, not a person. Nothing here shows a method is
safe on real customer traffic.

## Amendments

1. **`rome_local` objective (recorded while writing `surgery3.py`, before any WS4
   output).** The pre-registered locality term (KL on neighbour prompts during δ
   optimization) is a no-op in study 2's optimizer: δ is injected only at the edited
   subject's token positions, so neighbour prompts never receive it and their KL is
   constant. The locality-preserving variant instead acts on the rank-one key
   direction: the second-moment matrix used in `u = C⁻¹k* / (k*ᵀC⁻¹k*)` is augmented
   with the keys of 12 never-measured companies (60 prompts, all five relations),
   scaled to 0.5 × trace(C), so that ΔW changes other subjects' keys less. Everything
   else is as registered. Continuations are 12 new tokens (study 2 used 8) because the
   semantic measure reads the first clause.

2. **WS4 selection averaging bug (found in the smoke run on 2 calibration facts, before
   any WS4 test output).** The selection step averaged per-fact neighbour-unchanged,
   world-accuracy and perplexity-change values with `rate()`, which counts truthy values,
   so any non-zero value became 1.0. Fixed with an arithmetic `mean()`; `rate()` now
   refuses floats. The selection rule itself is unchanged. The gated-memory "revert"
   check was also strengthened from a no-op to a digest comparison of every layer's MLP
   down-projection against digests taken before any edit. The same smoke run showed
   MEMIT destroying the model on one calibration fact (perplexity ×5.8·10⁵): its solve
   used the raw second-moment matrix, which is singular when estimated from fewer tokens
   than key dimensions. MEMIT now adds the same ridge ROME already used
   (`RIDGE × mean diagonal`, study 2's constant) before scaling by λ.
3. **`lora_facts` epochs (WS5).** The registered text says "20 epochs, chosen on
   calibration facts". Implemented as: epochs ∈ {5, 10, 20}, chosen by mean
   paraphrase + held-out accuracy on the 8 calibration facts (ties to fewer epochs),
   lr 1e-3, r 8. Recorded before any WS5 run.
4. **Blinded rater.** The independent rater is a separate model session given only the
   ticket facts and the reply (no arm, no rubric verdict), shuffled. It is not a human
   rater, and CodeProof's `eval judge` report says so; it is agreement between two
   automated raters, not human calibration.
5. **WS3 conditional-steering defect and re-run (found when the first full run
   crashed in `steer_cond`, after the calibration and the first seven test arms).**
   The steering hooks stayed active during the gate probe's own forward pass. For the
   first batch the probe read fully steered layer-L activations, and for later batches
   it read activations gated by the previous batch's decisions. The run crashed on the
   last batch (4 rows against an 8-row gate). Fix: hooks are disabled during the
   probe pass. Calibration never uses the gate, so the re-run reuses the first run's
   calibration results and choices (`--reuse-calibration`, file digest recorded) and
   re-runs every test arm from scratch with greedy decoding. The first run's files are
   kept as `ws3/run1_crashed_*`, and its seven partial test arms are reported only
   as a determinism check against the re-run. Finished arms are now checkpointed with
   their per-row replies.
6. **WS4 scope reduced for measured hardware (recorded 2026-12-18, before any WS4 test
   output; only the calibration selection at layer 3 existed).** On this host
   (4 CPU cores, no GPU, shared with WS3), one ROME value optimisation took
   2.5–6 minutes. One locality probe (neighbours, world facts and 8,192-token
   perplexity) took about one minute. The registered plan needs about 190 value
   optimisations and about 150 probes, which is more than 15 hours of CPU. The container
   is also reclaimed whenever the session is idle. Under the brief's "where hardware
   permits" clause:
   - Edit counts are N ∈ {1, 5, 10, 25}. **N = 50 is not executed** and is reported
     as not run, not as a result. The first 25 test facts are exactly tenant A, so
     every edit is a tenant-A edit and tenant B's 25 facts stay an unedited isolation
     control at N = 25. Deltas are computed only for facts that are edited.
   - The gated-memory threshold grid in calibration is τ ∈ {0.7, 0.9} (was
     0.6–0.9).
   - Selection results are checkpointed per layer and range, so a restart does not
     repeat finished calibration probes.
   - Everything else is unchanged: layers {3, 6, 9}, MEMIT ranges, update, removal,
     isolation, revert checks, locality ROME to N = 10, and the selection rule.
   - WS5's facts comparison uses the same first 25 test facts for **every** arm
     (prompting, retrieval, gated, hybrid, LoRA), so all methods are compared on
     identical data. The store for prompting and retrieval still holds all 58
     statements as distractors. (Recorded before the WS5 facts run.)
