# L1b: L1 again, with correct generation, on facts L1 never touched (registration)

Date: 2027-01-01. Status: **registered by the owner's decision ("Register L1b new facts"); built, frozen and run on the owner's
go-ahead ("Build and run L1b"); results in [L1B_RESULTS.md](L1B_RESULTS.md).**

L1 ([registration](L1_REGISTRATION.md), [results](L1_RESULTS.md)) ran but is invalid. The frozen probe generates in
left-padded batches. In the vendored Ouro code, a padded batch generated with the cache is wrong from the second
token on, at 2 or more loops. L1b asks the same question with the same model, editor, arms, loop counts, hypotheses,
bars and analysis. It changes only three things, all fixed now: how text is generated, which test facts are used,
and two checks that generation is correct. Nothing else is adjusted, and nothing is taken from L1's numbers,
including the exploratory ones.

**Question (unchanged):** in Ouro-1.4B, does a ROME edit made at the trained loop count (4) still give the new fact,
and still leave the rest of the model alone, at 1, 2, 3, 6 or 8 loops? And is any loss specific to the weight edit,
or does putting the fact in the prompt lose it too?

## 1. What is the same as L1

Sections 1–5 of the L1 registration and both of its amendments stand, except where section 2 below changes them:

- **Model:** Ouro-1.4B at `574fa66`, float32, digest-checked. The vendored code runs unchanged under transformers
  4.57.6. Early exit is off.
- **Editor:** the frozen ROME editor `weight_edit.py`, unchanged, on `layers[ℓ].mlp.down_proj`. The layer grid is
  {4, 8}.
- **Arms:** R (frozen editor, key from the last loop), R-mean (the same `v`, key averaged over the 4 loops) and C
  (the fact's `statement` before the prompt).
- **Loop counts:** T ∈ {1, 2, 3, 4, 6, 8}.
- **Measures:**
  - efficacy and paraphrase for every fact;
  - side effects on the first 8 facts, against the unedited model at the same T: neighbourhood on 22 prompts,
    world facts kept, perplexity on 2,048 wikitext tokens;
  - the rule for when a loop count is usable.
- **H1, H2, H3, the Wilson intervals and the void rules:** word for word as in L1 section 4. The analysis is the
  frozen `l1_analysis.py`, unchanged (sha256 `f375d252…`).
- **Neighbour prompts, world facts and context prefixes:** the same sets as L1. They are reference sets, not the
  holdout.
- **Data source:** as in L1's amendment. Facts and neighbours come from Campaign III's `facts.json`; world facts and
  prefixes from `facts.py`.
- **Limits:**
  - 20 h of wall time, with the same cut rules: test facts are cut from the end of the list until the timing fits;
    it stops if fewer than 12 remain, or fewer than 6 side-effect facts;
  - CPU only, 4 threads, no paid computing, no new download;
  - one heavy job at a time;
  - a checkpoint after every fact.

## 2. What changes

1. **Generation, one prompt at a time.** Every generation in the probe runs with a batch of one, so there is no
   padding. That means the editor's reference outputs, efficacy, paraphrase, neighbourhood and world facts, at every
   T, in the layer choice and in the run. `weight_edit.py` is not modified: the L1b harness calls its generation
   with `batch=1`. The diagnostics showed that this is correct at every loop count: on Ouro-1.4B at T = 1 and 4 it
   matched a greedy loop without the cache on 16 of 16 prompts, and on the tiny Ouro at 1, 2 and 4 loops.

2. **Test facts 21–40.** These are entries 21 to 40, in file order, of the 50 `test` facts in `facts.json`. L1 used
   entries 1–20, and no entry from 21 to 40 was ever run through Ouro:
   - 20 companies, none of them in facts 1–20;
   - the same five relations (city, CEO, product, founding year, hours);
   - all made up.

   The side effects are measured on the first 8 of them (entries 21–28). These facts were used in Campaign III on
   Qwen models, not on Ouro.

   **Layer choice:** the same 4 calibration facts as L1, at T = 4, arm R only, with the same rule. The higher mean
   of efficacy and paraphrase wins, and a tie goes to the lower layer. Those facts choose the layer and are never
   judged. L1's choice was made with broken generation and is not reused.

3. **Two generation checks.** Both are fixed now, and a failure of either is a harness failure.
   - **Before the freeze, a test on the tiny Ouro.** At 1, 2 and 4 loops, the harness's generation must equal a
     greedy loop without the cache, token for token, on a batch of prompts of different lengths. A second test checks
     that the harness really calls generation with a batch of one.
   - **At the start of the run, on Ouro-1.4B, before any edit.** At every T, the harness's generation of the first
     8 world-fact prompts, 6 new tokens each, must equal the greedy loop without the cache, token for token. A single
     mismatch stops the run before the first edit. It is recorded, with its outputs, as void: generation not
     verified.

   The timing check is repeated with the new generation: one calibration fact on the chosen layer, timed end to end.
   The projection and any cut are recorded before the first test fact.

**Void conditions, in full:** the three from L1, and the start-of-run generation check failing.

## 3. What L1b cannot show

- Everything in L1's "What it cannot show" section still applies: one model, one editor, one type of made-up
  company fact, 20 facts.
- The L1 run's outputs have been seen, including an exploratory count on one prompt per fact. L1b's rules were
  written before any L1b measurement and are L1's rules unchanged, but whoever reads L1b has seen L1.
- The layer-choice facts were also run in L1, with broken generation. They choose the layer and are never judged.
- No result here changes the configuration of record, a promotion gate or the no-fine-tuning hold.

## 4. Build and run (after the owner's go-ahead)

Build:

- `experiments/looped/l1b.py`: it reuses `l1.py`'s code, with generation at batch 1, facts 21–40 and the
  start-of-run check.
- Tests on the tiny Ouro.
- The timing check.
- `L1B_FREEZE.md` with the sha256 of every file the run depends on, committed before the first test fact.

Run: `benchmarks/looped/l1b/run.json`. Then the raw output is committed, `l1_analysis.py` is run on it unchanged,
and the results are written up in `L1B_RESULTS.md`.
