# Weight surgery protocol: rank-one edits of fictional business facts (Personalization, study 2)

Written before any run of this study. Changes after the first run go under
"Amendments" with their reason. Results: [PERSONALIZATION_RESULTS.md](PERSONALIZATION_RESULTS.md).

## Question

Can stable business facts (a company's head office, its chief executive, its
best-selling product) be written into a pretrained model's weights with a
targeted rank-one edit, with no gradient training of the model? Specifically:
do the edits (1) work on the prompt they were made with, (2) generalize to
paraphrases never used in the edit, (3) leave other knowledge and general
language ability intact, (4) survive being applied in sequence, (5) replace
an earlier edit cleanly, and (6) undo exactly? And how do they compare with
simply putting the fact in the prompt (the zero-training alternative)?

All companies and facts are fictional. No real person, company or customer
data is written into any weights.

## Method

Rank-One Model Editing (ROME; Meng et al., 2022), implemented here in
`experiments/personalization/weight_edit.py` following the paper's update rule. No
code from the original repository is copied.

- Edited module: the MLP output projection (`mlp.down_proj`) of one decoder layer.
- Key `k*`: the input to that projection at the subject's last token, averaged over
  the edit prompt preceded by 10 fixed generic prefixes and by no prefix.
- Value `v*`: the projection's output at that position plus a vector δ, optimized
  with Adam (25 steps, learning rate 0.5) to minimise the target's negative
  log-likelihood over the same prompts, plus 0.0625 × KL divergence of the
  next-token distribution after "{subject} is a" (keeps the subject's other
  properties), plus a small weight decay on δ; δ's norm is clamped to 4× the
  original value's norm. Only δ is optimized; no model parameter receives a
  gradient update.
- Update: `ΔW = (v* − W k*) (C⁻¹ k*)ᵀ / (k*ᵀ C⁻¹ k*)`, where `C` is the
  second-moment matrix of the projection's inputs over about 20,000 tokens
  of WikiText-2 (train split), with a small ridge term for numerical stability.
- Edits are kept as separate delta records (layer, ΔW digest, the vectors that
  produce it, the base weight's digest). The model's weights are rebuilt from
  the unmodified base plus the active deltas, so an edit is undone by rebuilding
  without it, verified by digest. Original checkpoints are never overwritten.

## Model and data

- Qwen2.5-0.5B-Instruct, revision `7ae557604adf67be50417f59c2c2f167def9a775`, fp32,
  CPU, plain-text completion prompts (no chat template), greedy decoding.
- 14 fictional companies, 3 relations (head office city, chief executive,
  best-selling product): `experiments/personalization/facts.py`.
  - 4 calibration facts: used only to choose the layer.
  - 10 test facts: the edits that are measured.
- Per fact: one edit prompt (used to compute the edit) and 3 paraphrase prompts
  (never used in computing it), including a question form.
- Specificity probes:
  - neighbourhood: the same relation prompts for fictional companies that were
    not edited, compared with the unedited model's own continuations;
  - world knowledge: 40 well-known facts (capitals, authors, chemical symbols,
    and so on); only those the unedited model already answers correctly are kept,
    and their accuracy after editing is measured;
  - language modelling: perplexity on the first 8,192 tokens of the WikiText-2 test split.

## Measures

- efficacy: greedy continuation of the edit prompt starts with the target.
- paraphrase: the same, on the 3 held-out paraphrases.
- neighbourhood: share of unedited-company prompts whose continuation (first 8 tokens) is unchanged.
- world: accuracy on the kept world-knowledge facts.
- perplexity change, relative to the unedited model.

## Layer selection (calibration facts only)

Candidate layers {3, 6, 9, 12, 15} of 24. For each, edit each calibration fact
alone and measure paraphrase success, neighbourhood and world accuracy. Choose
the layer with the highest paraphrase success among layers whose mean world
accuracy drop is at most 5 points; ties go to the earlier layer. The test facts
are not used for any choice.

## Arms (test facts, chosen layer)

1. **single**: each of the 10 facts edited alone into the unedited model.
2. **sequential**: the 10 edits applied one after another, each computed on the already-edited model; measured after all 10.
3. **contradiction**: after the sequential edits, fact 1 is edited again to a new value; the old value must no longer be produced.
4. **revert**: the model rebuilt without any edit; its weights must match the base digest exactly.
5. **random control**: for each fact, a rank-one update of the same Frobenius norm in random directions at the same layer: does the damage come from editing, or from any change of that size?
6. **in-context**: no edit; the fact stated in the prompt ("Fact: …\n") before each paraphrase.

## Success rule (pre-registered)

Single edits **succeed** if, over the 10 test facts: efficacy ≥ 90%, paraphrase
success ≥ 70%, mean neighbourhood unchanged ≥ 90%, mean world-accuracy drop
≤ 5 points, and mean perplexity increase ≤ 2%.

Sequential editing is reported against the same thresholds, measured after all 10 edits.
Contradiction succeeds if the new value is produced on the edit prompt and on at least
2 of 3 paraphrases, and the old value on none. Revert succeeds only on an exact digest match.

Whether edits are **worth it compared with prompting** is reported, not
assumed: if in-context facts reach equal paraphrase success, the edit saves
prompt tokens but nothing else. Compute cost (seconds per edit, statistics
collection once per layer), artifact size per edit, and inference overhead (none
once ΔW is merged) are reported.

## Limits stated in advance

One model, 10 test facts, short factual completions, greedy decoding, CPU.
Paraphrase success uses prefix matching of the continuation, which misses correct
answers phrased differently. Facts about fictional subjects test injecting new
associations; editing facts the model already holds may behave differently and
is not tested. A positive result here would not show that weight editing is safe
for large or frequently changing knowledge: retrieval remains the default for that.

## Amendments

1. Recorded after layer selection, before any test-fact result. The layer rule ranks
   by paraphrase success subject to the world-accuracy limit and ignores leakage
   onto other companies. On the calibration facts, neighbourhood-unchanged was 65%
   (layer 3), 50% (6), 7% (9), 19% (12) and 31% (15), so the rule could have chosen
   a leaky layer. It chose layer 3 (paraphrase 83%, tied with layer 9, tie to the
   earlier layer), which also leaks least, so the gap did not change the choice.
   Future protocols must include neighbourhood in layer selection. The analysis
   runs unchanged.
