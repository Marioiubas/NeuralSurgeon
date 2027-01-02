# L2: does cheap localization agree with exact localization in a looped model? (registration)

Date: 2027-01-02. Status: **registered by the owner's decision ("register l2"); nothing built or run.** Building and
running need the owner's go-ahead. The proposal is study L2 of
[LOOPED_TRANSFORMERS_REVIEW.md](../../docs/research/LOOPED_TRANSFORMERS_REVIEW.md). The only step taken before this
registration is a timed step, as C1 did (section 7): it loaded Ouro-1.4B and timed passes on random tokens, without
any task, patching or attribution.

**Question:** in Ouro-1.4B, which runs one stack of 24 layers 4 times, does attribution patching (AtP) pick the same
sites as exact activation patching, when a site is a layer *at one loop*? Does it find a planted ROME edit? And does
its error depend on the loop, as it would if later loops repair what earlier loops are given?

This is C1's question ([registration](../track_c/C1_REGISTRATION.md), [results](../track_c/C1_RESULTS.md)) on a
looped model. It is about one method's agreement with another. It says nothing about what the model "does".

## 1. Model and environment

- **Ouro-1.4B** at `574fa66`, float32, digest-checked, the vendored code run unchanged under transformers 4.57.6
  (`experiments/looped/ouro/`, see its NOTICE), 4 loops (the trained count), early exit off. As in L1 and L1b.
- **No generation.** Every measurement is a forward pass, with or without a backward pass, with `use_cache=False`.
  Every batch repeats one prompt, so no row is padded. The generation defect found in L1 (padded batches with the
  cache, at 2 or more loops) does not arise; a test in section 6 checks that a batch of identical rows equals one row.
- The base weights are never written. The planted edit in task B exists in memory only, is reverted after each
  edit, and the revert is checked by digest.

## 2. Sites

A site is **(component, layer, loop, position)**:

- **component:** `resid` (the decoder layer's output), `attn` (`self_attn.o_proj`'s output) or `mlp`
  (`mlp.down_proj`'s output), as in C1;
- **layer:** 0–23;
- **loop:** 1–4. Each module runs once per loop, so its *t*-th call in a forward pass is loop *t*. The hooks count
  calls; section 6 tests the counting;
- **position:** the positions listed per task below, not every position (cost, section 7).

**Positions.** The positions come from C1's results on Qwen, which are published and were seen before this
registration. In C1's task A, every one of the 200 top-10 `attn`/`mlp` sites per size (20 facts × 10) at 0.5B and
1.5B was at the fact's value tokens or at the last token; none was at the question's subject or elsewhere. The
review's suggestion (the subject's last token and the last token) fits task B, not task A.

- **Task A:** every value token, and the last token. With the Ouro tokenizer, values are 1 to 6 tokens, so 2 to 7
  positions per fact. Positions before the first value token are identical in the clean and corrupted runs. There,
  exact recovery and AtP are both exactly 0, so leaving them out loses nothing.
- **Task B:** the subject's last token (where ROME writes) and the last token (where the answer is read).

**Layer-level sites (secondary).** A weight is shared by all 4 loops, so a user who wants to find *which weight*
matters asks about the layer, not the loop. A layer-level site is (component, layer, position) with the clean
activation patched in at all 4 loops at once. AtP's layer-level estimate is the sum of its 4 per-loop estimates.

## 3. Tasks

Both tasks are C1's and WS2's, with the prompts, tokens, metric and rules unchanged:

- **A. In-context fact.**
  - Clean: `Fact: {edit prompt} {target}.\n{first held-out question}`. Corrupted: the same with an alternative value
    with as many tokens (WS2's `same_length_alt`).
  - Metric LD: the log-probability of the target's first token minus the alternative's, at the last position.
  - *Usable*: an alternative exists, and LD clean − LD corrupted ≥ 1.
  - Facts: from `test` index 10 onward in file order, the first 20 usable, as in C1. With the Ouro tokenizer, 23 of
    those 40 facts have an alternative of the same length (counted on tokens only, before this registration). So the
    number measured is **20, or every usable fact if fewer than 20 are usable, and at least 16** (section 5).
- **B. Planted edit (positive control).**
  - A ROME edit of one fact by the frozen editor `weight_edit.py`, as L1b used it: layer 8 (the layer L1b's
    registered choice picked on the 4 calibration facts), `v` computed at 4 loops, the key from the last loop.
  - Clean: the edited model. Corrupted: the base model, on the edit prompt.
  - Metric: LD between the target and the base model's top token, at the last position. An edit *took* if LD edited
    − LD base ≥ 1.
  - Facts: `test` facts 1–6, as C1's B.

The facts are Campaign III's `facts.json` (made up companies).

- A's facts include facts 11–40, which L1 (invalid) and L1b used in a different task: editing the weights.
- B's facts 1–6 were edited in L1, whose generation was broken. Whether those edits took, by LD, was never measured.
- No Ouro patching or attribution number exists for any of them.

## 4. The two methods and the measures

With `a` the activation at a site and Δ = LD clean − LD corrupted, per fact:

- **Exact:** recovery = (LD with the clean activation patched in at that one site − LD corrupted) / Δ. One position
  per batch row, one (component, layer, loop) per batch, as C1's `exact`. Layer-level sites are patched the same
  way, at all 4 calls.
- **AtP:** estimate = (a clean − a corrupted) · ∂LD/∂a, the gradient taken on the corrupted run, divided by Δ. This is
  one forward and one backward pass per fact, with every one of the 288 per-loop activations kept. Plain AtP, as in
  C1. AtP\* is not part of this study and will not be added after the results are seen.
- **Baselines**, at no extra cost:
  - the norm ‖a clean − a corrupted‖ alone;
  - chance, the expected overlap of 10 sites drawn at random (calculated, not sampled).

Sites are ranked per fact by signed value, largest first. Ties go by component, then layer, then loop, then
position.

**Primary (A):** the overlap of the 10 best sites among the per-loop `attn` and `mlp` sites, as the mean over A's
facts. That is 2 × 24 × 4 × (number of positions) sites per fact. `resid` sites are left out, for C1's reason
(near-ties among sites that each carry the whole difference).

**B:** whether `mlp`, layer 8, at the subject's last token, is among the 10 best layer-level `attn` and `mlp` sites,
for exact and for AtP, per edit that took. This is judged at the layer level because the planted edit is in a shared
weight and acts at every loop. The per-loop ranks and values at that site, at loops 1–4, are reported.

**Loop question (H-loop):** per fact in A, let the error at loop *t* be the mean |AtP − exact| over the per-loop
`attn` and `mlp` sites at loop *t*. AtP's error is called **larger at the first loop** if err(1) > err(4) in at
least 15 of 20 facts (a two-sided sign test, p ≈ 0.04), or the same share of the facts measured if fewer. It is
called **larger at the last loop** if err(4) > err(1) in that many. Otherwise it is **not loop-dependent by this
test**. This is reported as its own finding and is not part of the pass rule.

**Secondary**, reported and not judged, per fact and overall:

- the overlap over all per-loop sites including `resid`;
- Spearman's rank correlation over per-loop `attn` and `mlp` sites (median over facts), overall and per loop;
- the overlap ranked by absolute value;
- the overlap of the 10 best layer-level `attn` and `mlp` sites;
- the per-loop overlap (the top 10 within each loop's sites);
- the exact recovery of each (component, layer, position) at each loop, to show which loop carries an effect;
- the two baselines;
- C1's per-fact overlaps on the same facts at 0.5B and 1.5B, beside L2's (the facts are the same; the models, sites
  and positions are not, so this is a description, not a test);
- **coverage:** AtP is computed at every position, at no extra cost. The share of AtP's top 10 over all positions
  that falls in the measured positions is reported. If it is below 0.8 on average, the report says that the
  measured positions may miss sites that matter.

## 5. How it is judged

**Void** (reported with its reason, no verdict):

- B: fewer than 4 of the 6 edits took, or exact patching finds the planted edit in fewer than 5 of those that took.
  Then the exact method is not working here and there is nothing to compare with.
- A: fewer than 16 usable facts finished, whatever the reason (too few usable facts, or the time limit).
- The harness check at the start of the run fails (below).
- A revert digest does not match, the model does not load in the pinned environment, or memory runs out.

**L2 passes** if the mean primary overlap is at least **7 of 10**, and AtP finds the planted edit in at least as
many of the edits that took as exact patching does, less one. These are C1's bars for a size.

- **Passed:** both.
- **AtP unreliable here:** a mean primary overlap below 5 of 10.
- **Not passed:** otherwise (an overlap between 5 and 7, or B fails).
- In every case, if AtP's mean overlap is not above the norm baseline, the report says that AtP added nothing over
  the norm here, even if it passes.

With 20 facts, the mean overlap has a standard error of roughly 0.3 (C1's per-fact spread was 5–10). A verdict within
about half a site of a bar is weak evidence and is called that.

**Harness check at the start of the run, before any number is read.** For the first A fact, the recovery at `resid`,
layer 23, loop 4, last position must be 1 within 1e-4. Nothing after it feeds the logits at the last position, so
patching it must bring the clean LD back. The corrupted LD from the AtP pass must also equal the recorded one within
1e-4. Both are repeated for every fact and edit and recorded. A failure at the first fact stops the run as void
("harness not verified"). A later failure is recorded and that fact is not judged.

**Freeze.** The harness `experiments/looped/l2.py`, the analysis `experiments/looped/l2_analysis.py`, their tests
and the digests of every file they depend on are committed before the measured run (`L2_FREEZE.md`). After that, a
change is allowed only for a crash or a failed harness check, and every change is recorded with its reason.

## 6. Tests before the freeze (tiny random Ouro, no download)

- The hooks count calls, and patching call *t* with the module's own activation leaves the logits unchanged
  exactly, at every loop.
- Patching call *t* changes only what runs after call *t*: the activations of earlier calls are unchanged.
- A batch of identical rows gives the same logits as one row.
- Exact recovery at a position before the first difference is 0, and at `resid`, last layer, last loop, last
  position, it is 1.
- The layer-level patch equals patching all 4 calls one after another in one pass.
- On a model made linear (a test stand-in), AtP equals exact.
- The analysis on hand-made inputs: overlap, ties, chance, the sign test, the void rules and the verdicts.

## 7. Costs and limits

The timed step (2027-01-02, 4 threads, random tokens of length 30, best of 2; script
[l2_timing.py](l2_timing.py), raw numbers [timing.json](../../benchmarks/looped/l2/timing.json)):

| Pass at 4 loops | Seconds |
|---|---|
| forward, 1 row | 1.60 |
| forward, 2 rows | 2.13 |
| forward, 8 rows | 6.01 |
| forward, 30 rows | 21.2 |
| forward and backward, 1 row, all 288 per-loop activations kept | 3.11 |

Peak memory was 8.8 GB. Each module ran 4 times per forward pass, as expected.

Exact patching per fact takes 288 per-loop passes and 72 layer-level passes, each with one row per position:

- **Task A:** 2–7 rows, mean about 3.7, so about 24 min per fact. 20 facts take about 8 h.
- **Task B:** 2 rows, so about 13 min per edit, plus the editor. From L1b, that is about 10 min of covariance once
  and about 6 min per edit. 6 edits take about 2 h.
- **Total:** about 10–11 h.

Every position at every site would have been about 2 h per fact, or about 40 h for task A alone. That is why the
positions are restricted.

**Limit: 16 h of wall time.** Before the freeze, a timing check on one calibration fact (A) and one calibration edit
(B) is timed end to end and projected. If the projection is over the limit, A's facts are cut from the end until it
fits, down to 16; below that, the run does not start. The projection and any cut are recorded before the first
measured fact. A checkpoint is written after every fact and edit, and the run resumes from it.

- CPU only, 4 threads. No model tokens, no paid computing, no new download, no training. No frozen file and no
  pinned checkpoint is changed.
- One heavy job at a time: nothing that loads a model runs beside it.
- Results in `benchmarks/looped/l2/run.json`, strict JSON. A measure that could not be made is `null` with a status,
  never zero.

## 8. What it cannot show

- That a site *explains* a behaviour, or that finding it helps with anything.
- Anything about other looped models, other loop counts than the trained 4, longer prompts or other tasks.
- Agreement at positions that are not measured, beyond the coverage check.
- Whether AtP\* or another method would agree better.
- Agreement of exact patching with the truth. Exact patching is the yardstick here, checked only through the planted
  edit.
- Why AtP's error depends on the loop, if it does. H-loop is a sign test on an error measure, not a test of repair.
- The positions were chosen from C1's Qwen results, which had been seen. They are fixed here, before any Ouro number.
- No result here changes the configuration of record, a promotion gate or the no-fine-tuning hold.
