# L1 results: **invalid, harness failure found after the run**

Date: 2027-01-01. Registration: [L1_REGISTRATION.md](L1_REGISTRATION.md). Freeze: [L1_FREEZE.md](L1_FREEZE.md).

**Verdict: none.** The run completed: exit 0, 20 test facts, 8 of them with side effects, 7.3 h, peak 13.5 GB, every
revert digest matched. But the measurement it rests on is broken above 1 loop. The frozen probe generates in
left-padded batches. In the vendored Ouro code under transformers 4.57.6, generation from a padded batch with the
cache is wrong from the second generated token on, at 2 or more loops. H1, H2 and H3 are therefore **not judged**. This is
not a negative result about ROME in a looped model, and it must not be quoted as one.

The frozen analysis was run as registered, and its output is kept ([judged.json](../../benchmarks/looped/l1/judged.json)).
It reads "H1 fails, H2 not testable, H3 edit-specific". Those readings are computed from invalid measurements and
stand for nothing.

## What went wrong

The probe in `weight_edit.py` (frozen, unchanged) calls `model.generate` on batches that are padded on the left to
the longest prompt. After the run, the outputs looked wrong: at T = 4 even the unedited model gave text like
`" Paris at:-\n - from with"` for "The capital of France is", and the context arm reached only 25 %.

Two checks, both kept:

- **Ouro-1.4B** ([diagnostics/l1_generation_check.py](diagnostics/l1_generation_check.py), output
  [generation_check.json](../../benchmarks/looped/l1/generation_check.json)). It takes 16 prompts: 3 test facts and
  4 world facts, all unedited. It generates them three ways: the probe's padded batch, one prompt at a time, and a
  greedy loop with no cache.
  - At T = 1 all three agree on all 16.
  - At T = 4, one at a time and no cache agree on all 16 (`" Paris.\n\n## Step 2"`). The padded batch gets the first
    token right and then garbage. It is right only on the one prompt that had no padding.
- **Tiny random Ouro**, no download ([diagnostics/ouro_padded_generation_repro.py](diagnostics/ouro_padded_generation_repro.py),
  output [padded_generation_repro.txt](../../benchmarks/looped/l1/padded_generation_repro.txt)).
  - At 1 loop, the padded batch with the cache equals one prompt at a time.
  - At 2 and 4 loops it does not. The same padded batch without the cache does equal it.

So the fault needs all three at once: padding, the cache and more than one loop. A probable cause is that Ouro's
`UniversalTransformerCache` keeps an empty `layers` list, so the library's `get_mask_sizes` returns only the query
length when it builds the padding mask during decoding. That is not shown, and it does not explain why 1 loop is
unaffected. It is recorded as a suspect, not a cause.

**What this did to the measurements:**

- In `Probe.fact`, the edit prompt and its 3 paraphrases form one batch. The edit prompt was never the longest, so it
  was padded in all 20 facts. Efficacy at T ≥ 2 is therefore invalid throughout. Only its first token was measured
  correctly.
- The question-and-answer paraphrase was always the longest of the four. It was never padded, so 1 of the 3
  paraphrases per fact was measured correctly.
- Neighbourhood compares 8 generated tokens against a reference made the same way, so it is invalid at T ≥ 2.
- World facts are usually decided by their first token, which was right, but this is not guaranteed. They are
  unreliable, and the "usable loop count" decision rests on them.
- The layer choice (4 calibration facts, efficacy and paraphrase at T = 4) used the same probe, so it is invalid too.
  Layer 4 was chosen, with score 0.417 against 0.375 for layer 8.

Why the tests did not catch it: the harness tests on the tiny Ouro check the structure (the loop keys, the arms,
the reverts and the layer grid). They do not compare batched generation with unbatched generation. The L3 study
does not generate, so it is not affected. C1 ran on Qwen models, which do not loop.

## What still stands (measured without generation)

These do not use `generate`, or use it on one unpadded prompt only.

- **Reverts:** after every arm at every fact, the edited weight was restored and its digest matched the base. The
  model files were only read.
- **Perplexity** (one forward pass over 2,048 wikitext tokens, no padding): for the edited model against the unedited
  one at the same T, the mean change over the 8 side facts is at most 0.2 % at every T, for R and for R-mean.

  | T | 1 | 2 | 3 | 4 | 6 | 8 |
  |---|---|---|---|---|---|---|
  | R, mean perplexity change | +0.16 % | +0.08 % | +0.08 % | +0.02 % | 0.00 % | +0.06 % |
  | Unedited perplexity | 69.4 | 12.9 | 8.9 | 8.4 | 8.8 | 9.2 |

- **What the frozen editor does in a looped model** (medians over the 20 test facts, layer 4). The editor's own
  objective reached a negative log-likelihood of 0.004 for the new target. It does so with the change added in
  every loop, which is not what the weight change does.

  | Loop t | 1 | 2 | 3 | 4 |
  |---|---|---|---|---|
  | Cosine of the subject key in loop t to the last loop's key | 0.51 | 0.75 | 0.94 | 1.00 |
  | R: `uᵀ k_t`, the share of the intended change added in loop t | 0.50 | 0.79 | 0.97 | 1.00 |
  | R-mean: `uᵀ k_t` | 1.09 | 1.07 | 0.99 | 0.86 |

  The frozen editor's rank-one update, with its key from the last loop, adds about half of the intended change in
  loop 1 and almost all of it in loops 3 and 4. R-mean spreads it more evenly. The two directions have a median
  cosine of 0.84. This is what section 2 of the registration predicted. It says nothing yet about whether the fact
  is produced.

## Exploratory only: the one unpadded prompt

This is not registered, not judged, and it is one prompt of four per fact. Only the question-and-answer paraphrase
was generated without padding. The counts below are facts of 20 that give the new target on it. The unedited model
gives it on none, at any T.

| Arm | T = 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|
| R | 1 | 8 | 8 | 10 | 7 | 6 |
| R-mean | 2 | 8 | 8 | 9 | 6 | 6 |
| C (statement in the prompt) | 2 | 18 | 18 | 16 | 17 | 16 |

Read with care: on this one phrasing, at the trained depth, the edit gives the new fact for about half of the
facts. The counts at other depths are a little lower, and the prompt arm is far ahead at every T ≥ 2. One prompt per
fact is a small and possibly unrepresentative sample, and the layer was chosen on invalid data. This is a reason to
rerun, not a finding.

## What a valid run needs

Decided on 2027-01-01 (owner, "Register L1b new facts"): option (b). L1b is registered in
[L1B_REGISTRATION.md](L1B_REGISTRATION.md); it is not built or run.

- **Generation that is correct at every loop count:** one prompt at a time, or a padded batch without the cache. The
  frozen `weight_edit.py` stays unchanged; the L1 harness would call its generation with batches of one.
- **A harness test that compares batched generation with unbatched generation** at 1, 2 and 4 loops on the tiny
  Ouro, so the fault cannot come back.
- **A new timing check,** because one-at-a-time generation is slower. The 20 h limit and the cut rules stay.
- **A decision about the facts.** The first 20 test facts have now been seen through this run. There are two
  options:
  - (a) rerun on the same facts, recorded as an amendment for a harness failure;
  - (b) register L1b on test facts 21–40 of the same `facts.json`, which L1 never touched, with the same calibration
    facts for the layer choice.

  The workstream rules say not to keep adjusting an already-seen holdout, which points to (b).

## Files

| File | sha256 |
|---|---|
| `benchmarks/looped/l1/run.json` (raw run) | `6161b2d90780258d3312d3b47aa98cb7cf93b369393770b600992e1a06c8280f` |
| `benchmarks/looped/l1/run.log` | `d729b4e38662cf244651a09165d05ecd406e68cc954ae012859aa63aef0ff611` |
| `benchmarks/looped/l1/judged.json` (frozen analysis; not valid) | `e33fec66ad9a35216d41f16f730d580f2524b858907c50e7829c07068cc22169` |
| `benchmarks/looped/l1/generation_check.json` | `e3ec51bfc3b7e4805a97556b1d94762df8a3addd7672f916441d364c37eb3f89` |
| `benchmarks/looped/l1/padded_generation_repro.txt` | `2b23e7144378e705778a8363b30061a65da6657483483e2e7c14854721159b98` |
| `experiments/looped/diagnostics/l1_generation_check.py` | `ff540ac4affbf3c36eefc7b27fccc6b5c1c20618f61241425e31c2d7fe3bf116` |
| `experiments/looped/diagnostics/ouro_padded_generation_repro.py` | `43d36c83043cac2ace3331a74cc15b0ab952bd5665c514dd57f620ca42b9b00b` |

All frozen files still match their digests in [L1_FREEZE.md](L1_FREEZE.md). No configuration of record, promotion
gate or the no-fine-tuning hold is affected.
