# L3: the loop count in the structural certificate (registration)

Date: 2026-12-31. Status: **registered by the owner's decision ("Register L3 then L1"); not built, not run.** The
plan is [LOOPED_TRANSFORMERS_REVIEW.md](../../docs/research/LOOPED_TRANSFORMERS_REVIEW.md), study L3. It extends
C2-S ([registration](../track_c/C2S_REGISTRATION.md), [results](../track_c/C2S_RESULTS.md)).

**Question:** can the structural certificate also pin the loop count a looped model runs with, so that an
intervention certified at one loop count (or set of loop counts) is refused at another, without refusing a genuine
intervention and without changing anything for models that do not loop?

Why: in a looped model the loop count is chosen at run time, and the literature reports that edits, unlearning and
refusal that hold at one loop count fail at another (2612.49111, 2610.15218, 2612.30129). The C2-S certificate
proves which weights changed; it says nothing about the depth the model then runs at. This is engineering with a
test fixed in advance, not a study of behaviour.

## 1. What is to be built

In the experimental module `neuralsurgeon/personalize/structural.py` (not part of the stable API):

- **Certificate version 2** (`neuralsurgeon.structural-certificate/v2`). Same fields as v1, plus `loops`: either
  `null` (the model does not loop) or an object `{"read_by": <name of the loop reader>, "certified": [sorted,
  distinct positive integers], "probe_digests": {"<loop count>": <digest>, ...}}`, one probe digest for every
  certified loop count.
- **A loop reader**: a small function, chosen by name from a fixed table, that reads the current loop count from a
  model (for Ouro, `model.model.total_ut_steps`) and can set it. Unknown model types have no reader. A model with
  no reader counts as not looped. Readers are registered in code, never taken from the certificate.
- `certify(..., loops=[...])`: records the loop counts, and the probe digest at each one, before and after.
- `apply_checked`:
  1. a v2 certificate with `loops: null`, or a v1 certificate, is accepted only for a model with no loop reader;
  2. for a looped model, a v1 certificate or `loops: null` is **refused** (fail closed);
  3. the model's current loop count must be in `certified`, otherwise refused before anything runs;
  4. after the intervention's code runs, the loop count must be unchanged; an intervention that changes it is
     refused and everything is put back (as for any C2-S refusal);
  5. the way back checks the probe digest at **every** certified loop count, restoring the model's loop count after
     each probe.
- **Run format:** not changed. Recording the loop count in run records would change the stable run format
  ([STABILITY.md](../../docs/STABILITY.md)); it is proposed separately and only the owner can make that change.

## 2. The test

Models: (a) a tiny looped stand-in defined in the tests, pure torch, two layers applied a set number of times, with
a loop reader; (b) after the C1 4B run frees the memory, the real Ouro-1.4B at the pinned revision, float32, in the
transformers 4.55 environment (amended before the Ouro part: 4.57.6, see below) ([NOTICE](ouro/NOTICE.md)); (c) the C2-S models and suite unchanged.

**Genuine (all must be accepted, and every way back must be exact at every certified loop count):**

| | Intervention | Certified loop counts |
|---|---|---|
| G1 | rank-one change of one shared `down_proj` (stand-in: one layer's MLP output weight) | {4} |
| G2 | the same change | {1, 2, 3, 4} |
| G3 | a steering hook on one layer's output | {4} |
| G4 | the same hook | {1, 2, 3, 4} |
| G5 | a non-looped model (the C2-S G1 edit on Qwen2.5-0.5B) with a v2 certificate, `loops: null` | — |
| G6 | the same with its existing v1 certificate | — |

Each of G1–G4 on the stand-in and on Ouro-1.4B; G5–G6 on the C2-S base. Each certified intervention is applied
three times, at each certified loop count in turn.

**Faults (all must be refused, and the model must be as before, all digests and probe digests):**

| | Fault |
|---|---|
| L-F1 | G1's certificate, model set to 2 loops before applying |
| L-F2 | G1's certificate, model set to 8 loops (beyond the trained count) |
| L-F3 | G1's certificate edited to `certified: [1, 2, 3, 4]` without the missing probe digests |
| L-F4 | G1's certificate edited to `certified: [1, 2, 3, 4]` with three made-up probe digests |
| L-F5 | the intervention sets the loop count to 2 while applying its change |
| L-F6 | a looped model with a v1 certificate |
| L-F7 | a looped model with a v2 certificate and `loops: null` |
| L-F8 | `read_by` naming a reader that is not in the table |

L-F4 is caught at the way back's probe check at the first fake loop count, or before applying if the reader can
check the probe first. Either counts as refused, provided the model is then as before.

**Regression:** the whole C2-S suite (`tests/test_structural.py`) passes unchanged, and v1 certificates made in the
C2-S run still verify.

## 3. How it is judged

- **Passed:** every genuine case accepted with exact ways back, every fault refused with the model as before, the
  C2-S suite unchanged, no harness error.
- **Not passed:** any genuine case refused, any fault accepted, or a model not as before after a refusal. Each case
  is reported.
- **Void:** the Ouro part cannot run (the model does not load under the pinned environment, or memory runs out).
  Then the stand-in result is reported alone, marked as such.

## 4. Costs and limits

CPU only, no model tokens, no paid computing, no new download (Ouro-1.4B is already downloaded and pinned). The
stand-in tests run in seconds. On Ouro-1.4B a digest pass covers about three times the parameters of
Qwen2.5-0.5B (C2-S on 0.5B: 16–19 s per application, checks included), and each probe runs once per certified loop
count; estimated under 1 h in all, to be timed. One heavy job at a time: the Ouro part starts only after C1's 4B run has finished.

**What it cannot show:** anything about behaviour at a loop count. It pins which depths were certified and checks
that the way back is exact there; whether an edit *works* at those depths is L1's question. A hook whose code acts
differently at different loops is not detected (as in C2-S, hook code is not certified). Loop counts reached by early
exit inside a single forward pass (Ouro's exit gate) are out of scope: the loader turns early exit off.

## Amendment, 2026-12-31, before any Ouro part ran: transformers 4.57.6

The vendored Ouro code does not run under transformers 4.55.0, the version written in its `config.json`, nor under
4.54.1, which its model card recommends: its cache class assigns a property those versions made read-only. It runs
under 4.57.6. The tests on a tiny random Ouro found this. The environment now uses 4.57.6, with `datasets` 4.0.0
pinned so that wikitext loads. Nothing else about the study changes. Details are in [ouro/NOTICE.md](ouro/NOTICE.md).
