# C1: does cheap localization agree with exact localization as models grow? (registration)

Date: 2026-12-30. Status: **registered; nothing built or run.** Building and running need the owner's go-ahead. The
plan is [TRACK_C_ADVANCED_RESEARCH.md](../../docs/research/TRACK_C_ADVANCED_RESEARCH.md), study C1. The only step
taken before this registration is the timed step the plan asks for (section 6): it loaded each model and timed
passes on random tokens, without any task, patching or attribution.

**Question:** on the WS2 tasks, does attribution patching (AtP) pick the same sites as exact activation patching, at
Qwen2.5-0.5B, Qwen2.5-1.5B and Qwen3.5-4B?

This is about a method's agreement with another method. It says nothing about what a model "does".

## 1. Models

All already downloaded, run on CPU, never changed (the edited copies in task B exist in memory only).

| Size | Model | Revision | Layers | Type | Mixer at site `attn` |
|---|---|---|---|---|---|
| 0.5B | `Qwen/Qwen2.5-0.5B-Instruct` | `7ae557604adf67be50417f59c2c2f167def9a775` | 24 | float32 | `self_attn.o_proj` |
| 1.5B | `Qwen/Qwen2.5-1.5B-Instruct` | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` | 28 | float32 | `self_attn.o_proj` |
| 4B | `Qwen/Qwen3.5-4B` | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` | 32 | bfloat16 | `self_attn.o_proj` in every 4th layer, `linear_attn.out_proj` in the others |

4B runs in bfloat16 because float32 would not fit in memory; exact patching and AtP use the same type, so they are
compared at the same precision. Its linear-attention layers use the slow reference implementation in transformers
(the timed step showed this), which is correct but slow.

## 2. Tasks and sites

As in [WS2](../../docs/research/CAMPAIGN_III_PROTOCOL.md#ws2-causal-localization-activation-patching), with the
prompts, the tokens and the metric unchanged:

- **A. In-context fact.** Clean: `Fact: {edit prompt} {target}.\n{first held-out question}`; corrupted: the same
  with an alternative value with as many tokens (rule of WS2's `same_length_alt`). Metric LD: log-probability of
  the target's first token minus the alternative's, at the last position.
- **B. Planted edit (positive control).** A ROME edit of one fact by the frozen editor
  (`experiments/personalization/weight_edit.py`, used as it is; for 4B its function that finds an MLP is pointed
  to the language model's layers at run time, without the file changing). Clean: the edited model; corrupted: the
  base model, on the edit prompt. Metric: LD between the target and the base model's top token, at the last position.
  Edit layer: 3 at 0.5B (as in WS2) and 1.5B, 4 at 4B (an eighth of the depth).
  At 4B the edit is computed in bfloat16 like the rest; if the editor fails there, the edits did not take.
- **Site:** (component, layer, position) with component `resid` (block output), `attn` (mixer output) or `mlp`
  (MLP output). Every layer, every position.
- **Facts:** `benchmarks/open_models/personalization/2026-12-17-campaign3/data/facts.json`, split `test`.
  - A: from fact 11 onward (index 10), in file order, the first 20 usable facts at 0.5B and 1.5B, and the first
    10 at 4B. *Usable* is the WS2 rule: there is an alternative with the same token count, and LD clean minus LD
    corrupted is at least 1. Facts 1 to 10 were used in WS2 and are not measured here.
  - B: facts 1 to 6, as in WS2 B. An edit *took* if LD edited minus LD base is at least 1.

## 3. The two methods

For each fact, with `a` the activation at a site and Δ = LD clean − LD corrupted:

- **Exact:** recovery = (LD with the clean activation patched in at that one site − LD corrupted) / Δ. One position
  per batch row, as WS2's `patched`.
- **AtP:** estimate = (a clean − a corrupted) · ∂LD/∂a, the gradient taken on the corrupted run, divided by Δ. One
  forward and one backward pass per fact. Plain AtP, as described in
  [Kramár et al. 2024](https://arxiv.org/abs/2403.00745). That paper reports two kinds of false negatives of plain
  AtP and proposes AtP\*. **AtP\* is not part of this study**, and it will not be added after the results are seen.
- **Baselines for AtP**, at no extra cost: (i) the norm ‖a clean − a corrupted‖ alone, without the gradient; (ii)
  chance, the overlap of 10 sites drawn at random (calculated, not sampled).

## 4. Measures

Sites are ranked per fact by their signed value, largest first (sites that bring the clean behaviour back). Ties go
by component, then layer, then position.

- **Primary: overlap of the 10 best sites among the `attn` and `mlp` sites**, the mean over a size's facts in A.
  `resid` sites are left out of the primary measure, and this is decided now, before measuring: the residual stream
  at the value's tokens in early layers and at the last position in late layers carries the whole difference, so
  many `resid` sites recover close to 1 (WS2: 0.97 to 1.0 in layers 21 to 23) and their order among themselves is
  close to arbitrary. A top 10 full of near-ties would measure the ties, not the method.
- Secondary, reported, not judged: the same overlap over all sites including `resid`; Spearman's rank correlation over
  all `attn` and `mlp` sites (median over facts); the overlap ranked by absolute value; the two baselines; each per
  fact and per size.
- **B:** whether `mlp` at the edit layer, at the subject's last token, is among the 10 best `attn` and `mlp` sites, for
  exact and for AtP, per edit.

## 5. How it is judged

**A size is void** (counted neither as passed nor as failed, and reported with its reason) if:

- exact patching does not find the planted edit in at least 5 of the 6 B edits, or fewer than 4 edits took (then the
  exact method is not working here and there is nothing to compare with); or
- fewer usable A facts were finished than required (20, or 10 at 4B), with the time limit reached first, for example.

**A size passes** if: the mean primary overlap is at least 7 of 10, **and** AtP finds the planted edit in at least as
many of the edits that took as exact patching does, less one.

- **Passed:** every size passes.
- **Stop:** mean primary overlap below 5 of 10 at 1.5B. Then cheap localization is not trustworthy here, 4B is not
  run, and C1 ends. No other variant (AtP\*, integrated gradients, more facts) is tried in its place: that would be
  a new question with its own registration and the owner's go-ahead.
- Between 5 and 7, or a size failing in another way: **not passed**, reported as such, the next size still runs
  (except after the stop at 1.5B).
- In every case: if AtP's mean overlap is not above the gradient-free norm baseline, the report says that AtP added
  nothing over the norm here, even if it passes.

**Check of the harness before any number is read.** At 0.5B, exact patching is first repeated for WS2's first two
facts in A and compared with WS2's stored values
(`benchmarks/open_models/personalization/2026-12-17-campaign3/ws2/patching.json`). The largest difference must be
at most 0.001 (other thread count, other order of sums). Otherwise the harness is wrong: it is fixed, the fix is
recorded, and the check is repeated before anything else runs. These two facts are WS2's and not in the measured
set, so their AtP numbers, printed by the same run, are a trial and do not count.

**Freeze.** The harness, its tests and the digests of all its files are committed before the measured run
(`C1_FREEZE.md`). After that, a change is allowed only for a crash or a failed harness check, and every change is
recorded with its reason in the results.

## 6. Costs and limits

The timed step (2026-12-30, 3 threads, random tokens of length 30; script `c1_timing.py`, raw numbers
`benchmarks/track_c/c1/timing.json`):

| Size | One batched forward pass, 30 × 30 tokens | Forward and backward, 1 × 30 | Exact per fact in A (3 × layers passes) |
|---|---|---|---|
| 0.5B | 4.3 s | 0.7 s | about 5 min |
| 1.5B | 13.1 s | 2.4 s | about 18 min |
| 4B | 18.5 s | 2.3 s | about 30 min |

Estimated: 0.5B about 2.5 h, 1.5B about 7.5 h, 4B about 7 h (B including the covariance and the edits), about 17 h in
all on this computer. Limits: 4 h, 11 h and 10 h. A size stopped by its limit keeps its finished facts and is void if
too few are done (section 5). One heavy job at a time, run in the background with a checkpoint per fact.

**Amendment (owner, 2026-12-31, before 4B started):** the 4B limit is raised from 10 h to 16 h. Nothing else changes.
See `C1_FREEZE.md`.

- CPU only. No model tokens, no paid computing, no new download, no training. No frozen file and no pinned
  checkpoint is changed.
- Results, raw, per size: `benchmarks/track_c/c1/{0.5b,1.5b,4b}.json`, strict JSON. A measure that could not be made
  is `null` with a status, never zero.

## 7. What it cannot show

- That a site *explains* a behaviour, or that knowing it helps with anything. That needs a second study against a
  prompt, as WS3 did.
- Anything beyond these two tasks, these short prompts and these three models. Agreement on a fact task can differ
  from agreement on longer reasoning.
- Whether AtP\* or another method would agree better.
- Agreement of exact patching with the truth. Exact patching is the yardstick here, checked only through the planted
  edit.
