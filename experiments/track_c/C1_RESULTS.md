# C1 results: attribution patching (AtP) against exact activation patching

Status: **not passed** as registered (frozen analysis, `benchmarks/track_c/c1/judged.json`). 0.5B and 4B passed;
1.5B passed task A but failed task B (the planted edit), and every size must pass. Experimental research. Nothing here is
promoted or used by a product path.

Registration `C1_REGISTRATION.md`, freeze `C1_FREEZE.md` (with the owner's amendment of the 4B limit), raw output
`benchmarks/track_c/c1/{0.5b,1.5b,4b}.json` and logs, analysis `experiments/track_c/c1_analysis.py` (frozen).

| Raw output | sha256 |
|---|---|
| `0.5b.json` | `8737c3a786f844d04a4ab1029c30202464a4ea742a753c5c83911b26cd326af1` |
| `1.5b.json` | `324aa25e0f8ee0cedae479a59bfe9529228d44ae3c8fbb3e5f5df1ee18290f4d` |
| `4b.json` | `e93c80b1fc9710661b76a1268eef0829f46f6dbdecd8a8b3554ac815c8e4f078` |
| `judged.json` | `925727617f6f9f279cd9dbea9f1f7401233eb31ca4ff9a7b2caf34adde77ee10` |

## Question

Can a gradient estimate of patching effects (AtP: (a_clean − a_corrupt) · ∂LD/∂a, divided by Δ), which costs one
forward and one backward pass, stand in for exact activation patching, which costs 3 × layers batched passes per
fact? Measured as agreement of the 10 best `attn`/`mlp` sites on fact recall (task A), and as whether AtP finds a
planted ROME edit that exact patching finds (task B, the positive control).

## Harness check (before any number was read)

At 0.5B exact patching was repeated for WS2's first two facts and compared with WS2's stored values. Largest
differences 7.9e-7 and 6.7e-7 against the tolerance 1e-3: passed.

## Results per size

| | 0.5B | 1.5B | 4B |
|---|---|---|---|
| Model | Qwen2.5-0.5B-Instruct | Qwen2.5-1.5B-Instruct | Qwen3.5-4B |
| Number type | float32 | float32 | bfloat16 |
| A facts finished / required | 20 / 20 | 20 / 20 | 10 / 10 |
| A facts skipped (no same-length alternative) | 13 | 13 | 7 |
| **Primary: top-10 overlap, attn+mlp** (pass ≥ 7) | **8.70** | **8.60** | **7.70** |
| Gradient-free norm baseline | 1.65 | 1.20 | 1.60 |
| Chance | 0.063 | 0.054 | 0.044 |
| Overlap over all sites incl. resid (reported) | 3.45 | 1.90 | 0.50 |
| Overlap by absolute value (reported) | 8.50 | 8.45 | 7.70 |
| Spearman, attn+mlp, median over facts | 0.92 | 0.92 | **0.27** |
| B: edits that took / exact found / AtP found | 6 / 6 / 5 | 6 / 6 / **1** | 6 / 6 / 6 |
| **Size verdict** | **passed** | **not passed** (B) | **passed** |
| Median seconds per fact: AtP / exact | 1.16 / 357 | 3.81 / 1,337 | 22.3 / 1,965 |
| Hours used / limit | 2.73 / 4 | 8.42 / 11 | 9.01 / 16 (amended) |

The stop rule (overlap below 5 at 1.5B) did not fire, so 4B ran. AtP's overlap is far above the norm baseline at
every size, so the gradient term adds real information over the size of the activation difference alone.

## Task A: AtP agrees with exact patching on the model's own fact recall

On ordinary facts AtP's top 10 shares 8.6–8.7 sites with exact patching's top 10 on average at 0.5B and 1.5B, and
7.7 at 4B, against 1.2–1.65 for the norm baseline and 0.04–0.06 by chance. Per fact the overlap ranged 6–10 at the
two smaller sizes and 5–9 at 4B (one 4B fact, Larkspire Brewing, at 5). Including `resid` sites drops the
overlap to 0.5–3.45, as predicted in the registration (near-ties among residual sites that each carry the whole
difference); that is why they were left out of the primary measure before measuring.

**At 4B the top agrees but the rest does not.** Spearman's rank correlation over all `attn` and `mlp` sites, reported
and not judged, is 0.92 at both smaller sizes and 0.27 at 4B (per fact 0.22–0.33). So at 4B AtP picks mostly the same
few strongest sites as exact patching but orders the many weak ones very differently. This study does not separate
the possible causes: 4B differs from the other two at once in number type (bfloat16), architecture (three of four
layers are linear attention) and size. A user of AtP at 4B should trust its top few sites, not its full ranking.

## Task B: AtP misses most of the planted edit at 1.5B, not at 0.5B or 4B

Exact patching ranks the edited site (`mlp` at the edit layer, subject's last token) first in all 18 edits, at every
size, recovering 0.97–1.13 of the edit's effect from that one site. AtP's linear estimate at the same site
(exploratory script `experiments/track_c/c1_explore_b.py`, output `benchmarks/track_c/c1/explore_b.txt`; not
registered and not part of the verdict):

| Size | AtP value at the edited site (fraction of Δ) | AtP rank of the edited site |
|---|---|---|
| 0.5B | 0.23–0.37 in five edits, −0.01 in one | 1, 1, 3, 3, 3; 427 |
| 1.5B | 0.004–0.087 in five edits, −0.15 in one | 8, 11, 12, 23, 68; 556 |
| 4B | 0.14–0.34 in four edits; 1.47 and 2.59 in two | 1, 1, 1, 1, 1; 2 |

So at 0.5B and 4B AtP finds the planted edit (5 and 6 of 6), though its value there is not the edit's size: it
under-estimates at 0.5B (0.23–0.37 of Δ) and misses by both under- and over-estimating at 4B (0.14 to 2.59). At
1.5B it almost does not see it. One plausible reading, not tested here, is that a ROME edit can sit outside the
region where a first-order estimate holds. The edit's update norm was 15.6–18.8 at 0.5B, 24.2–46.3 at 1.5B and
9.1–12.1 at 4B, and the edited LD moved by 15.3–26.3, 4.6–28.6 and 16.9–30.6 units. The largest updates are at
1.5B, where AtP failed, but with three sizes that differ in other ways too, this is a pattern, not a cause. This is the case where an attribution method would be
most wanted (finding where a model was changed), and it is the case where it failed.

## What this means

- For finding which few sites matter most for a model's own fact recall, AtP is a usable cheap stand-in for exact
  patching on these three models: 7.7–8.7 of 10 shared sites, at about 340–350 times less time per fact at 0.5B and
  1.5B and about 90 times less at 4B. Its full ranking is good at 0.5B and 1.5B and poor at 4B.
- For finding a planted edit, AtP is not reliable: it found 5, 1 and 6 of 6. A check that a model was not edited at
  some site cannot rely on AtP alone; exact patching (or another method) is needed there.
- The registered verdict is **not passed**. No variant (AtP\*, integrated gradients) is tried in its place; that
  would be a new registration with the owner's go-ahead.

## Deviations, all recorded before or during the run

1. The smoke run saved only at its end; a 4B smoke cut off by my own `timeout` lost its A part. Fixed before the
   freeze (save after smoke A) and recorded in `C1_FREEZE.md`.
2. The 4B editor cost was measured separately (`c1_edit_timing.py`, `edit_timing_4b.log`): about 50 min per edit,
   which the registration's estimate missed.
3. **The 4B limit was raised from 10 h to 16 h by the owner** on 2026-12-31, before 4B started and with no 4B
   result seen. Only that number changed; both digests of `c1.py` are in `C1_FREEZE.md`.
4. The first 0.5B launch was stopped by me during model loading (before any checkpoint) because the session's
   background limit would have killed it; it was relaunched detached. No result was discarded.
5. The planted-edit ranks above come from an exploratory script written after the 1.5B result was seen; they explain
   the registered B result and do not change it.
6. **4B run 1 was killed by the kernel for lack of memory** about 3 h 50 min in, because I ran a test that loads
   another model beside it. **4B run 2 was lost to a container restart** 4–5 h in. Neither had reached a
   checkpoint. The one 4B result line seen before the final run (the first B edit took) chose nothing. Both logs
   are kept (`4b.oom_killed_run1.log`, `4b.container_restart_run2.log`). Run 3 used the same frozen files, seed and
   command; it took 9.01 h of the 16 h limit.

## Limits

- Three models (4B in bfloat16, the others in float32), short fact prompts, one corruption (same-length alternative value), one AtP variant. Agreement on
  longer reasoning may differ.
- Exact patching is the yardstick; it is checked against the truth only through the planted edit.
- Facts without a same-length alternative (13 of 33 at 0.5B and 1.5B, 7 of 17 at 4B) were skipped by the registered rule; the measured
  facts are therefore not a random sample of the fact set.
- CPU only, one computer; timings are for this machine (3 threads).
- No claim about causation beyond what patching measures; a site with a high patching effect is necessary in this
  setup, not an explanation of the behaviour.
