# Personalization results

Studies of changing a pretrained model's behaviour for one business without
fine-tuning. Every study is pre-registered before it runs; deviations are stated.
All business data is synthetic (fictional company "Northwind Supplies" and other
invented companies). Everything ran locally on CPU.

## Study 1: activation steering toward concise support replies

Protocol: [ACTIVATION_STEERING_PROTOCOL.md](ACTIVATION_STEERING_PROTOCOL.md).
Model: Qwen2.5-0.5B-Instruct, revision `7ae5576`, fp32, greedy decoding, at most 120 new tokens.
Data: `experiments/personalization/support_data.py`, seed 0; 64 construction pairs,
24 calibration and 48 test conversations, with disjoint names, cities, order numbers
and message wording between splits (SHA-256 per split in
`data_manifest.json`).
Raw results: [`benchmarks/open_models/personalization/2026-12-14-qwen05b-steering-concise/`](../../benchmarks/open_models/personalization/2026-12-14-qwen05b-steering-concise/).

The earlier, negative steering attempt (Experiment E in
[WEIGHT_INTERVENTION_RESEARCH.md](WEIGHT_INTERVENTION_RESEARCH.md)) pushed one
fixed vector at every position and broke the output at useful strengths. This
design differs: a direction from matched concise and verbose replies to the same
conversations, a strength proportional to the layer's own activation norm,
choice of layer and strength on a separate calibration split, three direction
seeds, and random, shuffled and reversed controls.

### Calibration (chooses the setting; not the result)

Unsteered: 4% concise and correct. Of the 15 layer × strength settings, the best
was layer 12 at α = 0.5 (62.5%); layer 16 at α = 0.5 reached 54%. At α = 1.0
every layer collapsed to fragments of 1 to 21 words.

### Test, pre-registered measure

`concise_correct`: at most 40 words, contains every required fact string (the
order number plus the amount, date or city), and not degenerate.

| Arm (48 conversations) | concise_correct | facts kept | mean words |
|---|---|---|---|
| none | 10.4% | 35% | 59 |
| prompt ("Keep your reply under 40 words.") | 27.1% | 27% | 13 |
| steer+, seed 0 | 66.7% | 67% | 15 |
| steer+, seed 1 | 72.9% | 73% | 14 |
| steer+, seed 2 | 70.8% | 71% | 15 |
| steer−, seed 0 | 0% | 0% | 92 |
| random direction ×3 | 0%, 0%, 0% | 8%, 2%, 52% | 65 to 88 |
| shuffled-sign direction | 0% | 0% | 103 |
| prompt + steer, seed 0 | 41.7% | 42% | 6 |

Exact McNemar tests: each seed against none, p ≤ 5 × 10⁻⁷; each against the prompt,
p ≤ 0.001; prompt + steer against the prompt, p = 0.25.

**Verdict under the pre-registered rule: success**, in all three seeds, and
"useful compared with prompting" also holds. Reversing the direction makes replies
longer, and every random and shuffled control scores 0%, so the effect comes from
the learned direction and not from perturbation of that size.

### Meaning audit (after the run; not pre-registered)

The pre-registered measure checks length and the presence of fact strings, not
whether the reply is true. Reading the samples showed replies that pass it while
saying the wrong thing, so every test reply of three arms was regenerated
(identical scores to the main run: 5, 13 and 34 of 48) and read. A reply counts
as faithful if it passes the measure and its statement of the resolution is not
false or self-contradictory. One rater, not blind to the arm, after the run:
treat it as a check, not a measurement.

| Arm | concise_correct | faithful | passing but unfaithful |
|---|---|---|---|
| none | 5 / 48 | 5 / 48 | 0 |
| prompt | 13 / 48 | 12 / 48 | 1 |
| steer+, seed 2 (median) | 34 / 48 | 12 / 48 | 22 |

Steering against the prompt on faithful replies: 6 conversations only steering
got right, 6 only the prompt got right (McNemar p = 1.0). Against none: 11 against 4 (p = 0.12).

The steered model falls into a few fixed templates that keep the strings and
lose the meaning:

- cancellations: "To withdraw NW-86562, you need to cancel the order. The refund
  amount is €319.13." The order is already cancelled.
- address changes: "The order NW-81426 was not delivered to Montreal." and "To
  change the order NW-81861 from Hanoi to Hanoi, …". The address was changed.
- replacements: "Replacement for NW-87168 was not shipped on 3 March". It ships
  on 3 March.
- refunds: "The refund was approved for order NW-87302." It states the amount
  in 2 of 8 refund replies; the prompt arm states it in 6 of 8.
- delays: in 3 of 8 it said a delayed order "was delivered on" the new date.

**Conclusion.** The direction does what it was built to do: it reliably makes
replies short (about 15 words), and the pre-registered result holds. It does not
make them better. On replies that are short, complete and true, it ties a
one-sentence prompt instruction, and it makes confident false statements in
about two-thirds of its passing replies (22 of 34). For customer-facing text this is a negative
result: a concision direction learned from 48 pairs is not a substitute for an
instruction, and the pre-registered measure was too weak to show that. Future
protocols in this series must include a meaning check (blind, preferably two
raters or a checked rubric) in the primary measure.

Cost: building the directions took 409 s for five layers (64 pairs); each
direction is 3.6 KB; no weights change. Steered replies took 52 to 60 s for 48
conversations against 113 s unsteered, because they are shorter.

## Study 2: rank-one weight edits of fictional business facts

Protocol: [WEIGHT_SURGERY_PROTOCOL.md](WEIGHT_SURGERY_PROTOCOL.md) (one amendment, recorded
before any test result). Model: Qwen2.5-0.5B-Instruct, revision `7ae5576`, fp32, CPU,
greedy decoding. Method: a ROME-style rank-one update of one layer's MLP output
projection; no gradient update of any model parameter. Data:
`experiments/personalization/facts.py`: 4 calibration and 10 test facts about invented
companies (head office, chief executive, best-selling product), 3 held-out
paraphrases each, 18 prompts about 6 never-edited companies, and 24 well-known facts
the unedited model answers correctly (of 40 probed). Before editing, the model gave
none of the test targets on any prompt.
Raw results: [`benchmarks/open_models/personalization/2026-12-14-qwen05b-weight-edits/`](../../benchmarks/open_models/personalization/2026-12-14-qwen05b-weight-edits/).

### Layer selection (calibration facts only)

| Layer | edit prompt | paraphrase | neighbourhood unchanged | world drop | perplexity |
|---|---|---|---|---|---|
| **3 (chosen)** | 4/4 | 83% | 65% | 0 pts | +0.01% |
| 6 | 4/4 | 58% | 50% | 0 pts | +0.02% |
| 9 | 4/4 | 83% | 7% | 2.1 pts | +0.03% |
| 12 | 4/4 | 67% | 19% | 4.2 pts | +0.06% |
| 15 | 4/4 | 58% | 31% | 2.1 pts | +0.04% |

### Test results (layer 3, 10 facts)

| Arm | edit prompt | paraphrase | neighbourhood unchanged | world drop | perplexity |
|---|---|---|---|---|---|
| single edits | 100% | 67% | 46% | 1.7 pts | +0.03% |
| 10 sequential edits | 80% | 63% | 0% | 4.2 pts | +1.06% |
| random rank-one, same norm (corrected, see below) | — | — | 75% | 1.25 pts | +0.32% |
| fact stated in the prompt, no edit | 30%* | 93% | — | — | — |

\* The prefix measure fails continuations that put a word before the target: 6 of
the 7 misses are correct (" the Netherlands. …", " the city of Montreal").

**Verdict under the pre-registered rule: single edits fail.** They pass efficacy
(≥ 90%), world accuracy and perplexity, and miss paraphrase (67% against ≥ 70%)
and neighbourhood (46% against ≥ 90%). Sequential edits fail more clearly: two
earlier edits were partly overwritten and every neighbour prompt changed.

- **Contradictory update** (Rotterdam → Vienna, applied on top of all 10 edits):
  succeeded. Vienna on the edit prompt and all 3 paraphrases, Rotterdam nowhere.
- **Revert:** rebuilding from the base without deltas gave bit-identical weights
  (SHA-256), and every side measure returned to its reference value.
- **Paraphrase misses are specific:** CEO edits generalize worst, e.g. "Matt Ashby"
  and "Mr. Ashby" for Daniel Ashby. City edits carried to 11 of 12 paraphrases.

### Post-hoc checks (not pre-registered)

A bug made every single edit save as `edit-001.pt`, so only the last survived
on disk (fixed: edit ids no longer repeat after a revert). The measurements above
used in-memory deltas and are unaffected. The random control, which took its norm
from those files, used one fact's norm for all ten. It was rerun with each fact's
own norm (the table shows the corrected value; the original run's figure was
81%). Recomputing all 10 edits reproduced every logged delta digest exactly.

What the changed neighbour continuations say: across 10 edits × 18 prompts,
97 continuations changed, 38 of them in the first word. **None contained the
edited target or any other test target**: the edit does not write its fact into
other companies. The changes are rewordings of invented answers about invented
companies, which have no correct value, e.g. "the city of New York, and its" →
"the city of New York, USA.". Still, the real edits change neighbours more often
than random updates of the same norm (54% against 25% of prompts). So the
leakage comes from the edit, not only from the sensitivity of an exact 8-token match.

### Conclusion

On this model a rank-one edit reliably installs a new fact for the sentence it was
computed from. It reaches two-thirds of rewordings, leaves general ability and
known facts essentially intact, can be overwritten cleanly, and undoes exactly.
It does not meet the pre-registered bar, and stacking ten edits erodes earlier ones
and disturbs everything nearby. Putting the fact in the prompt reached 93% of
paraphrases with no change to the model. For business facts this points to
retrieval or the prompt as the default. A weight edit is at most a narrow tool for a
few stable facts, and one that must be checked on rewordings before use.

Cost: 58 s per edit on 4 CPU cores, plus 124 s once per layer for input statistics
(20,000 WikiText-2 tokens). Each stored edit is 23 KB (two fp32 vectors). Once
merged, an edit adds no inference cost. Whole run: 68 minutes.

The SmolLM2-135M smoke run (3 facts, a code check) showed the same pattern more
strongly: every fact installed on the edit prompt, 1 of 9 paraphrases.
