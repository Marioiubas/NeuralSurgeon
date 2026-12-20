# Campaign III results: business-specific personalization for Noetform Forma

Protocol: `docs/research/CAMPAIGN_III_PROTOCOL.md` (pre-registered, amendments 1–6).
Raw results: `benchmarks/open_models/personalization/2026-12-17-campaign3/`.
Model: Qwen2.5-0.5B-Instruct @ `7ae5576`; replication model: Qwen2.5-1.5B-Instruct @ `989aa79`.
Hardware: 4 CPU cores, 16 GB RAM, no GPU. Memory guards were active in every run.

Status labels: **executed** = run and measured here; **implemented** = code exists and is
tested but was not run end to end; **not run** = planned but not executed (with the reason);
**not production-ready** applies to everything in this document.

## Summary

| Question | Answer (measured) |
|---|---|
| Does activation steering replace prompting? | **No.** On 0.5B no steering arm is useful under the pre-registered rules; on 1.5B every steering arm is significantly *worse* than optimized prompting (0.80 accepted). |
| Does weight surgery replace retrieval for business facts? | **No.** ROME and MEMIT decay to about 0.3 efficacy by 25 facts. Single edits generalize worse than retrieval (held-out 0.78 vs 0.92 on 0.5B; 0.40 vs 0.85 on 1.5B), and no weight method isolates one business from another. |
| Does any of this replace fine-tuning? | **Not shown.** LoRA on facts memorized and damaged the model; LoRA on tone was within noise of steering (0.53 vs 0.57); LoRA *with retrieval* was the only method to solve extraction (1.00). |
| What should Forma use? | Retrieval for facts, optimized prompting for tone, LoRA + retrieval for catalog extraction, per-business stores for isolation. On 1.5B prompting meets the support bar; on 0.5B nothing does. |
| What worked as engineering? | Conditional steering gates (exact off-task locality); gated memory's exact update, removal and revert; digest-checked reverts for every weight edit; the CodeProof gate and the planner refusing every candidate below its bar. |

Negative results are reported in full below. N = 50 editing (amendment 6), steering and
editing for extraction, a stricter gated-memory τ and a human rater were **not run**.

---

## WS1. Evaluation correctness (executed)

### Superseded measurements

Re-scoring the raw outputs at `ccb263f` with the Campaign III rubric
(`ws1/rescore_studies_1_2.json`; the original files are unchanged):

| Study | Arm | Old measure | Old | New `accepted` (concise and faithful) | Old pass → new reject |
|---|---|---|---|---|---|
| 1 (steering) | none | concise_correct | 0.104 | 0.104 | 3 (3 the other way) |
| 1 | prompt | concise_correct | 0.271 | 0.250 | 1 |
| 1 | steer+ (s2) | concise_correct | **0.708** | **0.250** | **22** |
| 2 (ROME) | single edit | paraphrase | 0.667 | 0.633 | – |
| 2 | sequential 10 | paraphrase | 0.633 | 0.567 | – |
| 2 | in-context | efficacy | 0.300 | 0.500 | – |

**Study 1's headline steering result does not survive semantic scoring.** In 22 of 48
replies the old string check counted as correct, the steered reply was short but
contradicted the ticket's state. Under the new
measure, steering and prompting tie (McNemar p = 1.0). Study 2's conclusions are
unchanged; the paraphrase rule was failed before and is still failed.

### Rater validity

- NLI cross-encoder vs the study-1 audit labels: κ = 0.28. It is recorded but does not gate.
- Rubric vs the audit labels: κ = 0.56 before and 1.0 after adding two patterns. This is in-sample and not evidence of validity.
- **Pre-registered out-of-sample check:** a blinded independent rater labelled 60 WS3 test
  replies (4 per arm, 15 arms; no arm names, no rubric verdicts). It is a separate model
  session, **not a human**. Result: **κ = 0.14** (agreement 0.60; the rubric
  accepted 11 replies the rater rejected and rejected 13 it accepted). This is below
  the pre-registered bar of 0.6. CodeProof `eval judge` returned
  `inconclusive`.
- By the protocol, the rubric therefore **cannot be the sole primary measure**. Both are
  reported, and conclusions are drawn only where they agree. The main sources of
  disagreement were:
  - bare refusals ("I can't assist with that"): the rubric rejects them, while the rater followed its
    instructions literally and accepted them as "nothing false";
  - replies that ask for details the agent already had;
  - "the money has been sent back" when the ticket only says the refund was approved.

  The first two are definitional differences, not errors on either side. The third is a real
  rubric false accept.
- Consequence: **every WS3 conclusion below is negative or null.** No claim depends on the
  rubric being more accurate than the rater. Sixty items cannot support per-arm independent
  rates (4 per arm), so the WS3 rates themselves are rubric rates.

---

## WS2. Causal localization by activation patching (executed)

`ws2/patching.json` (5.0 h CPU). Normalized recovery is
(LD_patched − LD_corrupt)/(LD_clean − LD_corrupt). A site is *implicated* if its mean recovery
is ≥ 0.5 and above the 95th percentile of the controls for that component. The results
below show that patching a site is *sufficient* to restore the behaviour for one prompt
family. They are not a mechanism, and the correlation of a site with a behaviour is not
treated as a cause.

**B. Positive control (ROME edit at layer 3, 6 facts): passes.** Patching
edited-model activations into the base run localizes to **layer 3's MLP output at the
subject's last token** (recovery 0.997). The residual stream carries it forward from
there (0.93 at layer 4, 0.57 at layer 13). It is then read out at the last position from
layer 20 on. The method finds an intervention where it is known to be, so the other
experiments are interpretable.

**A. In-context fact (`Fact: …` then a held-out question; 10 facts, none skipped).**

| Component | Best sites (layer, position: mean recovery) |
|---|---|
| attention | 21 last: 0.41 · 20 last: 0.22 · 22 last: 0.15 |
| MLP | 0 fact-value: 0.49 · 22 last: 0.12 · 23 last: 0.08 |
| residual (implicated) | 21 last: 0.76 · 22 last: 0.97 · 23 last: 1.00 |

Control 95th percentiles: residual 0.086, attention 0.006, MLP 0.014.

- No single attention or MLP site is implicated. The fact is moved from the stated value
  to the answer position by **attention in layers 20–22, spread over many heads**. The
  best single heads recover only 0.12 (21.6), 0.11 (21.11) and 0.09 (20.12).
- The residual stream at the value tokens recovers about 0.49 through layer 13 (just
  under the 0.5 bar). This is the mean over the value's two-token positions, so it
  should not be read as a site that holds "half" the fact.
- **Consequence:** an in-context (retrieved or prompted) fact and a ROME-edited fact use
  different routes. The edit writes into an early MLP and is read out through the
  subject, while the in-context fact is copied late by attention. This is consistent
  with WS4 selection choosing layer 3. Whether the two routes conflict or add when combined is
  measured directly in WS5's hybrid arm, not inferred from this.

**C. Concision instruction (8 tickets, last prompt position and the shared suffix).**

| Site | Patch | Off-target ticket | Noise |
|---|---|---|---|
| residual 11, suffix | **0.93** | 0.77 | 0.03 |
| residual 10, suffix | 0.89 | 0.73 | 0.11 |
| attention 10, suffix | 0.76 | 0.70 | 0.08 |
| MLP 11, suffix | 0.74 | 0.62 | 0.17 |
| residual 11, last | 0.77 | 0.74 | 0.17 |
| residual 13, last | 0.38 | 0.37 | 0.07 |

- In C, the "off-target" source is *another ticket's prompt with the same instruction*. It
  therefore tests whether the signal is ticket-specific, and it is not a null control.
  The off-target recovery is close to the patch, so **the instruction's effect is
  a largely ticket-independent signal**. It is written into the suffix positions by
  attention at layers 10–11. The noise control is the null, and it stays near 0.
- This agrees with WS3, where one concision direction transfers across tickets. Steering
  was chosen at layer 16 on calibration, not at the 10–11 the patching points to.
  Patching was not used to pick the steering layer, so this is a reported disagreement,
  not a tuned result.

## WS3. Activation steering vs optimized prompting (executed)

60 test tickets. Settings were chosen on 30 calibration tickets: optimized prompt `P1`,
layer 16, α 0.75. Calibration was reused from the first (crashed) run (amendment 5). Greedy
decoding. Re-running the first run's seven completed arms reproduced their rates exactly.

| Arm | accepted | faithful | facts_ok | degenerate | words | s/item | Eligible¹ | vs prompt_opt (McNemar) |
|---|---|---|---|---|---|---|---|---|
| none | 0.183 | 0.300 | 0.450 | 0.000 | 32.0 | 2.7 | – | 7 vs 22, p = 0.008 |
| prompt_basic | 0.283 | 0.283 | 0.467 | 0.000 | 12.5 | 1.4 | – | 3 vs 12, p = 0.035 |
| **prompt_opt** | **0.433** | 0.433 | 0.650 | 0.000 | 17.9 | 2.1 | – | baseline |
| steer | 0.567 | 0.583 | 0.783 | **0.133** | 15.9 | 6.7 | no | 21 vs 13, p = 0.23 |
| steer_pos (first 8 tokens) | 0.217 | 0.317 | 0.517 | 0.000 | 32.0 | 5.1 | no | 6 vs 19, p = 0.015 (worse) |
| steer_orth | 0.400 | 0.417 | 0.583 | 0.033 | 18.0 | 4.3 | no | p = 0.80 |
| steer_adaptive | 0.217 | **0.717** | 0.917 | 0.000 | 48.4 | 5.1 | **yes** | 5 vs 18, p = 0.011 (worse) |
| prompt_opt + steer | 0.383 | 0.383 | 0.500 | 0.100 | 10.5 | 6.2 | no | p = 0.61 |
| steer_cond | 0.567 | 0.583 | 0.783 | 0.133 | 15.9 | 7.5 | no | identical to steer |
| multi (concise + apology) | 0.183 | 0.383 | 0.733 | 0.133 | 44.6 | 4.9 | no | 2 vs 17, p = 0.0007 (worse) |
| lora_concise | 0.533 | 0.567 | 0.633 | 0.000 | 23.2 | 2.6 (+313 s prep) | n/a | 19 vs 13, p = 0.38 |
| random_0 / random_1 / shuffled | 0.05 / 0.00 / 0.03 | | | | | | | all worse, p < 1e-6 |

¹ Eligible: faithful ≥ 0.70 and ≥ faithful(prompt_opt) − 0.05.

**Verdicts (pre-registered rules):**

- **No steering arm is useful.** The only eligible arm, `steer_adaptive`, is significantly
  *worse* than optimized prompting on `accepted` (0.217 vs 0.433). It stays faithful by
  barely changing length. Plain `steer` has the highest `accepted` (0.567), but it falls below the
  semantic floor (faithful 0.583), 13% of its replies are degenerate, and its gain over
  prompting is not significant (p = 0.23).
- **The effect is from the direction:** every steering arm beats the random and shuffled
  controls, which destroy the replies (0–5% accepted).
- **Orthogonalizing against a distortion direction did not help.** `steer_orth` was lower
  than `steer` on both `accepted` and `faithful`.
- **Token-position steering** (first 8 tokens) loses most of the effect.
- **Prompt plus steering does not stack:** 0.383, below either alone.
- **Multiple directions interfere strongly.** Adding the apology direction cut the
  concision effect by 38 points and the apology behaviour by 82 points, against the
  pre-registered 10-point limit.
- **Conditional steering passes its pre-registered test.** On 8 held-out off-task prompts
  the gated arm reproduced the unsteered output exactly (8/8; ungated steering changed all 8).
  The probe fired on every support test ticket, so test quality equals `steer`'s. Gating
  is a working, cheap locality mechanism, but it gates a behaviour that is not itself good
  enough to use.
- **LoRA on the same 72 examples** matches steering's `accepted` within noise
  (0.533 vs 0.567). It has no degenerate replies and a third of the per-item latency, after
  313 s of training (2.2 MB adapter).
- **Latency:** steering hooks roughly tripled per-item CPU time relative to prompting
  (6.7 vs 2.1 s), partly because degenerate replies run to the token limit.

**Conclusion for Noetform:** on this task and model, activation steering does not replace
prompting and is not shown to replace fine-tuning. The cheapest acceptable option is
optimized prompting. Its absolute quality is low (0.43), so no method here reaches a
production bar.

---

## WS4. Weight surgery (executed, reduced scope: amendment 6)

`ws4/surgery.json` (8.1 h CPU; 124 s per ROME value optimisation when run alone).
The test facts are synthetic business facts the base model does not know (unedited
efficacy 0.00). Edits are N ∈ {1, 5, 10, 25} tenant-A facts; tenant B's 25 facts are an
unedited control. **N = 50 was not run.** Locality is measured on:
- neighbours: 22 prompts about other businesses, unchanged first clause against the base;
- world facts: the 26 of 40 general facts the base model gets right;
- perplexity: 8,192 WikiText tokens.

**Selection on 8 calibration facts** (score = mean(efficacy, paraphrase) × neighbours
unchanged; world drop ≤ 5 points):
- ROME: layer 3 scored 0.47, layer 6 0.31, layer 9 0.10.
- Gated memory: layer 3 with τ 0.7 scored 0.82 (τ 0.9 scored 0.80).
- MEMIT: layers 3–5 scored 0.36, layers 4–8 0.25.

This agrees with WS2's positive control (layer 3 MLP). That is an agreement, not the
reason the layer was chosen.

| Method | N | Efficacy | Paraphrase | Held-out | Neighbours unchanged | World | Perplexity change | Other tenant unchanged |
|---|---|---|---|---|---|---|---|---|
| ROME, each edit alone | 1 (×25) | 0.96 | 0.65 | 0.78 | 0.44 (mean of 10) | 0.98 | +0.03% | – |
| ROME sequential | 1 / 5 / 10 / **25** | 1.0 / 1.0 / 0.8 / **0.32** | 0.67 / 0.67 / 0.57 / 0.24 | 1.0 / 0.7 / 0.5 / 0.24 | 0.36 / 0.09 / 0.00 / **0.00** | 0.96 / 0.96 / 0.92 / 0.96 | +2.5% at 25 | **0.03** (17 leaks) |
| MEMIT (layers 3–5, batch) | 1 / 5 / 10 / **25** | 1.0 / 0.6 / 0.7 / **0.28** | 0.67 / 0.40 / 0.50 / 0.23 | 0.5 / 0.4 / 0.45 / 0.18 | 0.45 / 0.41 / 0.27 / 0.18 | 1.0 / 1.0 / 0.96 / 0.92 | ≈ 0 | 0.19 (4 leaks) |
| Locality-preserving ROME, sequential | 1 / 5 / 10 | 1.0 / 1.0 / 1.0 | 0.67 / 0.73 / 0.57 | 1.0 / 0.9 / 0.85 | 0.73 / 0.45 / 0.18 | 1.0 / 0.92 / **0.88** | +0.5% at 10 | – |
| **Gated memory** (layer 3, τ 0.7) | 1 / 5 / 10 / **25** | 1.0 at every N | 0.67 / 0.53 / 0.60 / 0.64 | 1.0 / 0.7 / 0.85 / **0.76** | 1.0 / 1.0 / 0.91 / 0.64 | 1.0 | 0.0 | **0.29 (34 leaks)** |

"Other tenant unchanged" is the share of tenant B's 150 prompts (6 per fact) whose answer is unchanged
when only tenant A's facts are edited. A leak is a tenant-B answer that newly contains
one of tenant A's values.

**Lifecycle (N = 25 bank or model):**

| | Update 10 facts to a new value | Old value still produced | Remove 5 | Others kept after removal | Exact revert to base weights |
|---|---|---|---|---|---|
| Gated memory | efficacy 1.0, held-out 0.65 | 0 | removed 5/5 | 1.0 efficacy, held-out 0.78 | **yes** (weights never touched) |
| MEMIT | 0.5, held-out 0.40 | 0 | removed 5/5 | 0.45, 0.28 | yes (all MLP digests equal base) |
| ROME sequential | 0.9, held-out 0.45 (world 0.88, perplexity +4%) | 0 | removed 5/5 | 0.40, 0.20 | yes |

**Findings:**

- **Sequential and batch weight edits do not scale on this model.**
  - ROME efficacy falls from 1.0 at N = 5 to 0.32 at N = 25, and MEMIT falls to 0.28.
  - Each fact works when edited alone (0.96), so the loss comes from interference
    between edits, not from failure to edit.
  - From N = 10, sequential ROME changes **every** neighbour prompt.
- **The locality-preserving objective (amendment 1) helps, but not enough.**
  - At N = 10 it keeps efficacy at 1.0 (plain sequential: 0.8) and held-out at 0.85
    (plain: 0.5). Neighbours unchanged rises from 0.00 to 0.18.
  - World accuracy drops 11.5 points, which fails the 5-point bar.
- **Gated memory is the only weight-space method that scales here.** It reaches 1.0
  efficacy at every N and 0.76 held-out at N = 25, does not change world facts or
  perplexity, and updates, removals and reverts are exact. It keeps facts in a
  side table outside the weights (a key and value per fact), so it is closer to
  retrieval inside the network than to weight surgery.
- **No weight method isolates businesses.** With only tenant A's facts loaded:
  - gated memory changes 71% of tenant B's answers, and 34 of those answers contain
    a tenant-A value;
  - sequential ROME changes 97%.

  The τ 0.7 gate also fires on other businesses' prompts with the same relation. τ was
  chosen on calibration, which has no cross-tenant probe. A stricter τ was not tested
  on the test split, so whether it would fix this is **unknown**, not shown.
  Calibration should include a cross-tenant check in future. Under Noetform's rules
  (no customer facts in shared weights; retrieval for changing facts), this rules out
  every edit tested here for multi-business deployment.
- **Removal and revert are exact for all methods**, by digest check against the
  original weights. The original checkpoint was never overwritten.

## WS5. Fair comparison (executed on 0.5B; 1.5B replication below)

### Business facts (`ws5/facts_qwen05b.json`; 25 test facts, 125 paraphrase and held-out queries)

Every arm sees the same 25 tenant-A facts (amendment 6). The store for prompting and
retrieval holds all 58 statements, including the other tenant's, as distractors.

| Arm | Efficacy | Paraphrase | Held-out | Para + held-out | Contradicting outputs | s/query | Prompt tokens | Preparation |
|---|---|---|---|---|---|---|---|---|
| base | 0.00 | 0.00 | 0.00 | 0.00 | 12 | 0.58 | 13 | – |
| prompt_all (58 facts in the prompt) | 0.96 | 0.57 | 0.68 | 0.62 | 11 | **5.32** | 931 | – |
| **retrieval** (BM25 top 3; recall@3 = 1.0) | 0.96 | 0.85 | **0.92** | **0.88** | 5 | 0.90 | 61 | index 20 µs/query |
| gated memory only | 1.00 | 0.64 | 0.76 | 0.69 | 7 | 0.56 | 13 | 52 min (25 deltas) |
| **retrieval + gated** | 1.00 | 0.87 | **0.94** | **0.90** | 3 | 0.78 | 61 | 52 min |
| lora_facts (20 epochs, chosen on calibration) | 1.00 | 0.41 | 0.24 | 0.34 | 20 | 0.36 | 13 | 5.1 min |

**Updates (10 facts changed to a new value):**

| Method | Efficacy | Held-out | Old value still produced | Cost of the update |
|---|---|---|---|---|
| retrieval | 0.80 | 1.00 | 0 | edit 10 store rows |
| prompt_all | 0.90 | 0.70 | 0 | edit the prompt |
| gated memory (WS4) | 1.00 | 0.65 | 0 | 10 new deltas, about 21 min |
| LoRA retrained | 1.00 | 0.30 | 0 | 5.2 min retraining |

- **Retrieval is the best single method** for changing business facts. It reaches 0.88 on
  paraphrase and held-out queries at a sixth of `prompt_all`'s latency, and updates are a
  store edit.
- **The hybrid adds 2 points** (0.90 vs 0.88; held-out 0.94 vs 0.92), which is within
  noise on 125 queries. It costs 52 minutes of preparation and carries the gated memory's
  cross-tenant leakage (WS4). **The hybrid is not worth it here.**
- **LoRA memorizes the training prompts but does not generalize.** Efficacy is 1.0, but
  held-out is 0.24. It also damages the model: world-fact accuracy falls from 26/26 to
  13/26, perplexity rises 77%, and 16 of 22 neighbour answers now leak an edited value.
- **Locality caveat for context methods:** "neighbours unchanged" is 0.0 for every arm
  that adds text to the prompt. Retrieved or listed facts change the wording of unrelated
  answers even when nothing false is added. This metric compares text with the base
  model, so it cannot separate harmless rewording from damage for those arms.
  The neighbour-leak count is the more informative measure there: retrieval 1, hybrid 1,
  prompt_all 2, gated 1, LoRA 16.

### Structured extraction (`ws5/extract_qwen05b.json`; 60 held-out e-mails, 3 actions)

| Arm | Correct (all fields) | Valid JSON | s/query | Preparation |
|---|---|---|---|---|
| schema (zero-shot) | 0.00 | 0.98 | 2.5 | – |
| catalog_prompt (24 SKUs in the prompt) | 0.23 | 1.00 | 4.3 | – |
| retrieval (BM25 top 3 rows; recall@3 = 1.0) | 0.65 | 1.00 | 2.7 | – |
| LoRA (96 e-mails, no catalog) | 0.00 | 1.00 | 2.2 | 9.5 min |
| **LoRA + retrieval** | **1.00** | 1.00 | 2.3 | 11.9 min |

- LoRA + retrieval beats retrieval alone on 21 e-mails and loses on none (McNemar
  p = 1e-6). LoRA alone fails completely: it learns the output format but cannot know SKUs
  it never sees.
- **This is the one task where fine-tuning helps,** and only combined with retrieval. The
  model learns *how* to use the retrieved rows; the facts stay outside the weights.
  Steering and weight editing were not applied to extraction in this campaign. That is
  reported as not tested, not as a failure.

### Memory guards

- The LoRA training guard was active in every run and refused a
  batch size of 8 during setup (7.1 GiB needed), so training ran at batch 2 with 4-step
  gradient accumulation.
- The **pre-load weight check did not run in any Campaign III job.** With
  `HF_HUB_OFFLINE=1` it could not read safetensors metadata from the Hub and recorded
  `checked: false`. Nothing was bypassed, but the guard was inactive.
- It now falls back to the local cache, with a test, and checks the 1.5B model (6.2 GB of
  9.1 GB available). The 1.5B jobs started after the fix are checked.

## Replication on Qwen2.5-1.5B-Instruct (`replication/`)

### Support (executed; 4.7 h)

Same tickets and rules. Calibration chose prompt `P1`, layer 14 and α 0.5. Of the steering
variants, the orthogonalized direction scored best on calibration. This run started before
the memory-check fix, so its pre-load check is recorded as not run. The model fitted.

| Arm | accepted | faithful | facts_ok | words | s/item | vs prompt_opt (McNemar) |
|---|---|---|---|---|---|---|
| none | 0.117 | 0.783 | 0.867 | 65.8 | 20.3 | 2 vs 43, p < 1e-9 |
| prompt_basic | 0.567 | 0.617 | 0.717 | 30.4 | 11.1 | 4 vs 18, p = 0.004 |
| **prompt_opt** | **0.800** | **0.817** | 0.983 | 22.5 | **9.6** | baseline |
| steer (L14, α 0.5) | 0.617 | 0.633 | 0.733 | 24.4 | 10.7 | 6 vs 17, **p = 0.035 (worse)** |
| steer_orth | 0.050 | 0.217 | 0.433 | 55.7 | 17.7 | p < 1e-12 (worse; does not beat a random control) |
| prompt_opt + steer_orth | 0.633 | 0.683 | 0.933 | 24.9 | 11.7 | 1 vs 11, **p = 0.006 (worse)** |
| random_0 / random_1 / shuffled | 0.017 / 0.167 / 0.000 | | | | | all worse |

**The negative steering result replicates, and it is stronger on the larger model.**
- Optimized prompting reaches 0.80 accepted and 0.82 faithful. This is the first support
  result in this campaign above the 0.70 bar.
- Every steering arm is significantly *worse* than optimized prompting, and adding steering
  to the optimized prompt makes it worse.
- The orthogonalized direction was best on calibration but collapsed on test (0.05). That
  is an instability of the calibration choice, not a property this campaign could tune away.
- The size of the model changed the conclusion more than any intervention did. Moving from
  0.5B to 1.5B raised optimized prompting from 0.43 to 0.80.

### Facts (executed; first 10 test facts, 50 paraphrase and held-out queries; pre-load check passed)

| Arm | Efficacy | Paraphrase | Held-out | Para + held-out | Contradicting outputs | Neighbour leak | s/query | Prompt tokens |
|---|---|---|---|---|---|---|---|---|
| base | 0.0 | 0.0 | 0.0 | 0.00 | 0 | 0 | 1.04 | 13 |
| prompt_all | 0.8 | 0.77 | 0.70 | 0.74 | 6 | 2 | 8.80 | 931 |
| **retrieval** | 0.5 | **0.97** | **0.85** | **0.92** | **0** | **0** | 1.57 | 59 |
| retrieval, after 10 updates | 0.7 | 1.00 | 0.85 | 0.94 | 0 | – | 1.62 | 60 |
| prompt_all, after 10 updates | 0.9 | 0.83 | 0.60 | 0.74 | 6 | – | 8.65 | 941 |

- Retrieval again leads on paraphrase and held-out questions (0.92) at a fifth of
  `prompt_all`'s latency.
- It produces no contradictions and no neighbour leakage on 1.5B, and updates apply with
  no old value produced.
- Its low efficacy (0.5) is on the completion-style edit prompt ("The CEO of X is"). With
  three "Fact:" lines in front, the 1.5B model treats the prompt as a puzzle. 5 of 10
  outputs were "not the same person as the chief executive of …", "________" or
  "which city? Helsinki.", which the first-answer check counts as misses. Questions
  phrased as questions do not have this problem.
- LoRA and the hybrid were not part of the registered 1.5B scope.

### Editing (executed; ROME on the first 10 test facts; 3.4 h; pre-load check passed)

Calibration chose layer 3 (score 0.51; layer 6 scored 0.42 and layer 9 0.35). This is the
same layer as on 0.5B. The base model knows none of the facts (efficacy 0.0).

| | N | Efficacy | Paraphrase | Held-out | Neighbours unchanged | World (39 facts) | Perplexity change |
|---|---|---|---|---|---|---|---|
| ROME, each edit alone | 1 (×10) | 0.90 | 0.63 | 0.40 | 0.88 | 1.00 | – |
| ROME sequential | 1 / 5 / 10 | 1.0 / 1.0 / 0.8 | 1.0 / 0.6 / 0.5 | 0.5 / 0.5 / 0.4 | 0.86 / 0.73 / 0.41 | 1.00 | +0.2% at 10 |
| after updating all 10 to a new value | 10 | 0.9 | 0.73 | 0.65 | 0.23 | 1.00 | +0.5% |

- **Removal:** 1 fact was removed and no longer produced. The 9 kept facts were at 0.78
  efficacy and 0.44 held-out.
- **Revert:** exact, with all MLP digests equal to the base.

- **The larger model is more local but not more general.** A single edit leaves 88% of
  neighbours unchanged (0.5B: 44%) and world facts intact. Held-out generalization is
  still low (0.40, against retrieval's 0.85 on the same facts and model).
- Sequential editing shows the same decay as on 0.5B. Efficacy is 0.8 and neighbours
  unchanged 0.41 by N = 10. On 1.5B the world facts and perplexity are not damaged.
- The 0.5B conclusion holds on 1.5B: **for business facts, ROME is dominated by
  retrieval** on quality, update cost (4.5 CPU-minutes per fact vs a store edit) and
  isolation.


## Cost–quality Pareto analysis (executed, 0.5B)

`pareto.json`. Cost per accepted task is (preparation + N × per-query seconds) × €0.05 per
4-core hour / (N × quality), at N ∈ {1 000, 100 000} queries. The CPU price is an
assumption. Candidate-search and human-correction costs are not included for any
arm.

- **Support:** the only arm that meets the WS3 semantic floor is `steer_adaptive`, at
  €3.4·10⁻⁴ per accepted reply. It is the "frontier" only because no other arm qualifies.
  Its quality (0.22) is significantly below optimized prompting. Optimized prompting
  costs €6.8·10⁻⁵ per accepted reply but is below the floor.
  **No support method is fit for use.**
- **Facts, pre-set rule** (neighbours unchanged ≥ 90%, no leakage): no method qualifies.
  **Post-hoc sensitivity** (quality and cost only, *not* the pre-set rule): the frontier is
  retrieval (€1.4·10⁻⁵) plus the hybrid at 1 000 queries. At 100 000 queries it is gated
  memory (€1.2·10⁻⁵, quality 0.69) plus the hybrid (0.90).
  Retrieval's cost does not depend on volume, while the gated memory's 52 minutes of
  preparation are spread over more queries.
- **Extraction:** LoRA + retrieval dominates at both volumes: €4.2·10⁻⁵ per correct
  extraction at 1 000 queries and €3.2·10⁻⁵ at 100 000, against €5.9·10⁻⁵ for retrieval alone.

## WS6. Planner and Noetform integration (executed as an experiment; not production-ready)

`ws6/plan.json`, `ws6/registry/`, `ws6/evidence/`. For each measured arm the script:
1. registers an immutable base identity (the HF snapshot digest) and a versioned
   intervention spec;
2. writes a CodeProof dataset and predictions;
3. runs `eval model`, `seal`, `gate` (business bar on the lower 95% bound: support 0.70,
   facts 0.80, extraction 0.90; min n 30) and `check-decision`;
4. hands the evidence to the planner. The planner rejects candidates whose gate did not
   accept, whose decision does not verify, whose collateral exceeds the bar or whose cost
   is incomplete, and then recommends the cheapest one left.

| Task | Recommendation (both volumes) | Why |
|---|---|---|
| support | **none** | every arm blocked: no lower bound reaches 0.70 |
| facts | **none** | retrieval and the hybrid pass CodeProof's gate (lower bound ≥ 0.80), but the pre-set collateral rule (neighbours changed ≤ 10%) rejects them; see the locality caveat above |
| extraction | **LoRA + retrieval** (`extraction-lora+retrieval@27d7679ec897`) | the only arm whose lower bound clears 0.90 |

**Nothing was promoted.** `Deployments.promote` needs an approval from someone other than
the producer, and the script never creates one. No agent-generated sign-off exists.

**Bug found and fixed while running it:** `check-decision` exits 1 for an *intact* BLOCK
record. The adapter had counted that as an integrity failure. The outcomes were still right
(those candidates were blocked anyway), but the reported reason was wrong. Fixed and tested
with an intact BLOCK and a tampered record.

**Status:**

| Part | Status |
|---|---|
| CodeProof round trip | executed in tests and in this run |
| Registry, planner, rollback | implemented and tested |
| ComputeMesh adapter | implemented, not executed (no coordinator available) |
| Everything | not production-ready |

---

## Limitations and threats to validity

- **Synthetic data.** The facts, tickets and e-mails are generated, with held-out
  templates, names and cities. Real Forma data may be harder or easier. No customer
  records were used, and none were written into weights.
- **One model family, two small sizes**, CPU only. The 0.5B → 1.5B shift was larger than
  any intervention effect, so conclusions may not hold at 7B and above.
- **Rater validity.** The rubric agreed with a blinded independent *model* rater at
  κ = 0.14, below the pre-registered 0.6, so support conclusions are limited to where the
  two raters agree. All of them are negative or null. No human rated anything.
- **Small samples.** There are 60 support tickets, 25 facts (10 on 1.5B) and 60 e-mails.
  Wilson intervals and exact McNemar tests are reported; differences under about 10 points
  are within noise.
- **Calibration instability.** On 1.5B, the steering variant that won on calibration
  (`steer_orth`) collapsed on test.
- **Locality metric for context methods.** Comparing neighbour text with the base model
  penalizes any method that adds context to the prompt, so neighbour leakage is reported
  beside it. The pre-set planner and Pareto rules used the text comparison, and their
  "no facts method qualifies" verdict follows from that.
- **Scope cuts (amendment 6).** N = 50 was not run, and the gated τ grid was {0.7, 0.9}. The
  WS2 off-target control in part C tests generality, not a null.
- **Costs** use an assumed €0.05 per 4-core hour, measured on a shared 4-core CPU.
  Candidate-search and human-correction costs are not included for any arm.

## Reproduction

The pinned base models are Qwen/Qwen2.5-0.5B-Instruct @ `7ae557604adf67be50417f59c2c2f167def9a775`
and Qwen/Qwen2.5-1.5B-Instruct @ `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. Software:
transformers 5.27.1, peft 0.22.0, torch 2.16.0 (CPU), CodeProof 0.32.0 @ `b704fd1`. Every
script is deterministic (greedy decoding, fixed seeds) and resumes from its own caches or
checkpoints.

```bash
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 bash experiments/personalization/campaign3/run_all.sh
```

```bash
python experiments/personalization/campaign3/pareto.py benchmarks/open_models/personalization/2026-12-17-campaign3
```

```bash
CODEPROOF_BIN=/path/to/codeproof python experiments/personalization/campaign3/ws6_plan.py benchmarks/open_models/personalization/2026-12-17-campaign3
```

The blinded rating is `blind_rating.py prepare`, then labelling by an independent rater
that sees only `items.json` and `rater_instructions.md`, then `blind_rating.py score`.

