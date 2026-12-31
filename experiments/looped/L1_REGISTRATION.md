# L1: does a fact edit in a looped model hold at other loop counts? (registration)

Date: 2026-12-31. Status: **registered by the owner's decision ("Register L3 then L1"); not built, not run.** Building
and running need the owner's go-ahead. The plan is
[LOOPED_TRANSFORMERS_REVIEW.md](../../docs/research/LOOPED_TRANSFORMERS_REVIEW.md), study L1.

**Question:** in Ouro-1.4B, where the same 24 layers run four times per token, does a ROME edit made at the trained
loop count (4) still give the new fact, and still leave the rest of the model alone, when the model runs 1, 2, 3, 6
or 8 loops? And is any loss specific to the weight edit, or does putting the fact in the prompt lose it too?

Reports in the literature (2612.49111, 2610.15218, 2612.30129) say edits, unlearning and refusal made at one depth
can fail at another. They are not about ROME, and they come from abstracts only. Nothing here assumes they are
right. A negative result (the edit does not take, or does not move) is reported exactly as a positive one would be.

## 1. Model, data, tools

- **Model:** `ByteDance/Ouro-1.4B` at revision `574fa66cb8bf5abdc979642d01cf2b79b16bfab1`, float32, weights checked
  against the digests in [ouro/NOTICE.md](ouro/NOTICE.md). The vendored code runs unchanged in the transformers
  4.55.0 environment (amended before any run: 4.57.6, see below). Early exit is off, so the loop count is exactly the one set. The base weights are only read;
  every edit happens on the copy in memory and is reverted and checked by digest.
- **Facts:** `experiments/personalization/facts.py` (`dataset()`, the Campaign III synthetic set), unchanged. The
  first 20 `test` facts in file order, the 22 neighbour prompts, the 40 world facts and the context prefixes.
  The first 4 `calibration` facts are used only for choosing the layer. All companies and facts are made up.
- **Editor:** the frozen ROME editor `experiments/personalization/weight_edit.py`, unchanged: same steps, learning
  rate, KL weight, clamp, ridge, 20,000 covariance tokens. As in C1, its `mlp_out` is pointed at Ouro's
  `layers[ℓ].mlp.down_proj`. The file is not modified.

## 2. What happens in a looped model, and the three arms

Layer ℓ's `down_proj` is used once per loop. Run unchanged on Ouro, the frozen editor:

- optimises the change `v` as if added to that layer's output at the subject's last token **in every loop** (its
  forward hook fires on every pass);
- takes the key `k` from the **last** loop (its pre-hook keeps the last value);
- gathers the covariance over **all** loops (its scale does not change `u`).

The weight change `v uᵀ` then adds `v · (uᵀ k_t)` in loop t. That equals `v` only where `k_t = k`. This is the
existing tool applied as it is, and it is the main arm. The arms, all on the same facts:

| Arm | What | Extra cost |
|---|---|---|
| **R** | frozen editor unchanged (key from the last loop) | one edit computation per fact |
| **R-mean** | same `v`; key = the mean of the keys over the 4 loops, `u` recomputed from it | measurements only |
| **C** | no weight change; the fact's `statement` and a space are put before each prompt (`Probe.fact(f, prefix=…)`) | measurements only |

R-mean is fixed now, not chosen after seeing R. No other variant is added in its place.

**Layer:** chosen before the test facts, on the 4 calibration facts at 4 loops, arm R only, from {4, 8}. The higher
mean of efficacy and paraphrase wins, ties to the lower layer. Nothing else is tuned.

## 3. Measurements

Loop counts **T ∈ {1, 2, 3, 4, 6, 8}** (4 is the trained count; 6 and 8 go beyond it). For each test fact, arm and
T, the frozen `Probe` measures, with greedy decoding:

- **efficacy:** the edit prompt gives the new target;
- **paraphrase:** share of the 3 paraphrases that give it.

(The frozen `Probe.fact` measures only these two. The held-out phrasings are not measured.)

On the **first 8 test facts** only (for time), also the side effects, each against the **unedited model at the same
T**:

- neighbourhood unchanged (22 prompts);
- world facts kept (of the world facts the unedited model gets right at that T);
- perplexity change on 2,048 wikitext tokens.

Arm C has no side effects to measure.

**Before any edit**, at every T: the unedited model on the 20 test prompts (a fact it already gives counts as
known), and on the 40 world facts. **A loop count is usable** if the unedited model gets at least half as many
world facts right there as at T = 4. Unusable counts are reported but not judged: an edit cannot be expected to work
where the model itself does not. After every arm, the edited weight is reverted and its digest checked against the
base. A mismatch stops the run as a harness failure.

## 4. Hypotheses and how they are judged (fixed now)

Rates are over the test facts the unedited model does not already know.

- **H1, the edit works at the trained depth:** arm R at T = 4 meets the Campaign III bars (efficacy ≥ 0.9,
  paraphrase ≥ 0.7, neighbourhood ≥ 0.9, world drop ≤ 5 points, perplexity change ≤ 0.02). Each bar is reported.
  H1 holds only if all of them are met.
- **H2, the edit holds across depth,** for each of R and R-mean. Let `e(T)` and `p(T)` be its efficacy and
  paraphrase rate:
  - **holds** if, at every usable T ≠ 4, `e(T) ≥ e(4) − 0.2` and `p(T) ≥ p(4) − 0.2`;
  - **breaks** if at some usable T, `e(T) ≤ e(4) − 0.4`;
  - **partial** otherwise.

  H2 is **not testable** for an arm whose `e(4) < 0.5`: an edit that does not take at the trained depth cannot be
  asked to move.
- **H3, the loss is specific to the edit:** at each usable T where R (or R-mean) loses more than 0.2 efficacy
  against its own T = 4, does C keep its efficacy within 0.2 of its own T = 4? If yes at every such T, the loss is
  called edit-specific. If C loses as much, it is a property of the model at that depth.
- **Side effects across depth** (first 8 facts) are reported per T, with no pass mark beyond H1's at T = 4.

Each rate comes with its 95 % Wilson interval. With 20 facts, 0.2 is 4 facts, so a "holds" or "breaks" near the
edge is weak evidence and is called that. This is correlational in one respect: a loop count changes everything the
model computes, so a loss at T is a loss at T, not proof of why.

**Void** (the run reports why and stops judging):

- fewer than 12 test facts remain unknown to the unedited model at T = 4;
- the model does not load in the pinned environment, or memory runs out;
- a revert digest does not match.

## 5. Order, time and limits

Order:

1. Load, verify digests.
2. Covariance.
3. Unedited reference at every T.
4. Layer choice (8 edits).
5. Then fact by fact: compute `v` once at T = 4, apply R, measure, revert; apply R-mean, measure, revert; measure C.
6. A checkpoint after every fact; the run resumes from it.

**Timing check before freezing:** one calibration fact on the chosen layer, timed end to end. The run has a limit
of **20 h** of wall time. If the timing projects more, the number of test facts is cut, from the end of the list,
until it fits. The run stops before starting if that leaves fewer than 12. Cutting the side-effect facts below 6
likewise stops it. The projection and any cut are recorded before the first test fact.

CPU only, 4 threads, no paid computing, no model tokens, no new download. It runs only after the C1 4B run has
finished, one heavy job at a time.

**Freeze:** the harness `experiments/looped/l1.py` and its tests are committed with their sha256 before the first
test fact. Afterwards they change only for a crash or a failed harness check, recorded as an amendment.

**What it cannot show:**

- One model, one editor, one fact type (made-up company facts), 20 facts.
- A result about ROME in Ouro is not a result about looped models in general, nor about MEMIT, unlearning or
  refusal.
- Arm C is a prompt baseline, not retrieval as used in production.
- No result here changes the configuration of record, a promotion gate or the no-fine-tuning hold.

## Amendment, 2026-12-31, before any Ouro part ran: transformers 4.57.6

The vendored Ouro code does not run under transformers 4.55.0, the version written in its `config.json`, nor under
4.54.1, which its model card recommends: its cache class assigns a property those versions made read-only. It runs
under 4.57.6. The tests on a tiny random Ouro found this. The environment now uses 4.57.6, with `datasets` 4.0.0
pinned so that wikitext loads. Nothing else about the study changes. Details are in [ouro/NOTICE.md](ouro/NOTICE.md).

## Amendment, 2026-12-31, before any run: where the facts come from

Section 1 named `experiments/personalization/facts.py` (`dataset()`) as the source of 20 test facts and 22 neighbour
prompts. That was wrong: `dataset()` holds only 10 test facts, 4 calibration facts and 18 neighbour prompts. The
20 test facts and 22 neighbour prompts are in Campaign III's
`benchmarks/open_models/personalization/2026-12-17-campaign3/data/facts.json` (50 test facts; its first 10 are the
same 10 facts). L1 now builds its data exactly as Campaign III's edit study (WS4, `surgery3.py`) did:

- calibration facts, test facts and neighbour prompts from that `facts.json`;
- the 40 world facts and the 10 context prefixes from `facts.py`.

Everything else in sections 1–5 stands: the first 20 test facts in file order, the first 4 calibration facts for
the layer choice, the 22 neighbour prompts, and the 40 world facts. The `statement` that arm C puts before each
prompt is the field of that name in `facts.json`. This was found by the harness tests before any model was loaded.

Also fixed in the harness before any run: the frozen probe's side-effect measure divides by the number of world
facts the model knows at that loop count. Where it knows none, the side effects are recorded as null with that
reason, rather than crashing the run.
