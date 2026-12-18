# Campaign III results: business-specific personalization for Noetform Forma

Protocol: `docs/research/CAMPAIGN_III_PROTOCOL.md` (pre-registered, amendments 1–6).
Raw results: `benchmarks/open_models/personalization/2026-12-17-campaign3/`.
Model: Qwen2.5-0.5B-Instruct @ `7ae5576`; replication model: Qwen2.5-1.5B-Instruct @ `989aa79`.
Hardware: 4 CPU cores, 16 GB RAM, no GPU. Memory guards were active in every run.

Status labels: **executed** = run and measured here; **implemented** = code exists and is
tested but was not run end to end; **not run** = planned but not executed (with the reason);
**not production-ready** applies to everything in this document.

> This document is being filled in as the runs finish. Sections marked *pending* have no
> results yet. No number in them should be inferred.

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
  with WS4 selection choosing layer 3. It also explains why the hybrid of retrieval and an
  edit in WS5 can conflict rather than add: the two routes meet only at the last
  layers.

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

## WS4. Weight surgery (*pending*)

## WS5. Fair comparison and replication (*pending*)

## WS6. Planner and Noetform integration (*pending*)

## Cost–quality Pareto analysis (*pending*)
