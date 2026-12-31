# C2-S: structural guarantees for interventions (registration)

Date: 2026-12-30. Status: **registered; the owner approved building and running on the same day.** Done,
passed: [results](C2S_RESULTS.md). The
plan is [TRACK_C_ADVANCED_RESEARCH.md](../../docs/research/TRACK_C_ADVANCED_RESEARCH.md), study C2, part 1.

**Question:** can every intervention this repository has built so far carry a record of exactly which weights it
changes, how much at most, that everything else stays as it was, and an exact way back? The record would be checked
each time the intervention is applied, without refusing a single genuine intervention and while refusing every fault
in a list fixed now.

This is engineering with a test fixed in advance, not a study of behaviour. A guarantee about **which weights**
change says nothing about **what the model then does**. That is part 2 of C2, registered separately.

## 1. What is to be built

An experimental function in `neuralsurgeon.personalize` (name to be fixed when built, e.g. `structural.py`). It is
not part of the stable API ([STABILITY.md](../../docs/STABILITY.md)).

**The record** (`neuralsurgeon.structural-certificate/v1`, strict canonical JSON) is made by the checker, not by
whoever produced the intervention. It holds what really happened when the intervention was applied once to the
pinned base:

| Field | Content |
|---|---|
| `base` | model, revision, weights digest (as in the candidate identity) |
| `candidate_digest`, `operation` | which candidate and which of its operations it belongs to |
| `changed` | for each changed parameter: name, shape, dtype, digest before, digest after, the largest absolute change, the Frobenius norm of the change, and optionally a declared rank |
| `untouched_digest` | one digest over every other parameter, in name order, with name, shape and dtype |
| `hooks` | for interventions that change no weight (steering, gated memory, an adapter not merged): the module names and kinds of what is attached |
| `way_back` | `restore` (the original tensors are kept and copied back) or `detach` (the hooks or adapter are removed). Subtracting a stored change is **not** a way back: in floating point `(w + d) - d` need not equal `w` |
| `probe_digest` | digest of the logits on one fixed probe input before applying, to check the way back |
| `environment` | torch version, BLAS, CPU type, thread count |

The record is a separate file bound to the candidate digest, like the evidence binding. It is not part of the
candidate identity, so no candidate id or digest changes.

**Checked when applied** (`apply_checked(model, certificate, apply)`):

1. Before: every listed parameter has its digest before; the untouched digest matches. Otherwise the base is not
   the one certified, and it is refused.
2. A copy of each listed parameter is kept. Then the intervention's own code runs.
3. After: every listed parameter has its digest after, and the untouched digest is unchanged. The measured change
   is finite and within the recorded largest change and Frobenius norm, and within the declared rank if one is
   given. For hook interventions, no parameter changed at all and only the listed hooks exist.
4. If any check fails, or the intervention's code raises: everything is restored, the model is checked to be
   identical to before (all digests and the probe digest), and the function raises.
5. The way back restores the copies (or detaches) and checks every digest and the probe digest against the state
   before.

Since the digest after is checked, a looser bound in an edited record cannot let a different change through.
Bounds are there to say *how much*, not to detect.

**Not changed:** promotion. `verify_promotion` and `Deployments.promote` do not demand a certificate. Whether they
should is a change of the promotion gates and only the owner can make it. No pinned checkpoint is written: the
checks work on a copy in memory and the base files are only read.

## 2. The test

All on the pinned base `Qwen/Qwen2.5-0.5B-Instruct` at revision `7ae557604adf67be50417f59c2c2f167def9a775`, float32,
CPU, with interventions this repository already has. No training, no download, no model tokens.

**Genuine interventions** (each must be accepted, and its way back must be exact):

| | What | From |
|---|---|---|
| G1 | 25 single ROME edits at layer 3, each on its own | `benchmarks/open_models/personalization/2026-12-17-campaign3/ws4/artifacts/single_L3.pt` |
| G2 | 25 sequential ROME edits as one intervention | same folder, `rome_seq_N50.pt` |
| G3 | MEMIT at layers 3 to 5 (rank-25 factors per layer, as saved) | same folder, `memit_N50.pt` |
| G4 | 6 LoRA adapters (rank 8, `q_proj` and `v_proj`), each merged into the weights | `benchmarks/open_models/campaign4/ws2/raw/runs/*/adapter/` (on this computer; not in git, see below) |
| G5 | the same 6 adapters, not merged (way back: detach) | same |
| G6 | one steering vector added at one layer by a hook, seeded, norm fixed now at 4.0 at layer 12 | made by the test; the structural check does not depend on what the vector means |

G1 and G4 also make a record on one copy of the base and check it on a fresh copy: the record must hold for a model
loaded again, not only for the object it was made on.

**Faults** (each injected into the apply code or into the stored record, applied to G1's first edit and to G4's
first adapter where it makes sense; each must be refused, with the model identical to before afterwards):

| | Fault |
|---|---|
| F1 | the apply code also writes one element of a parameter not in the record (+0.001) |
| F2 | the same, by the smallest float step (one unit in the last place) |
| F3 | the listed change is 1% larger than recorded |
| F4 | the listed change differs by one unit in the last place in one element |
| F5 | the base already holds another edit before applying |
| F6 | the kept copy is damaged in one element before the way back (must be detected and reported, not hidden) |
| F7 | a hook intervention that also changes a parameter |
| F8 | a hook still attached after detach |
| F9 | a changed parameter removed from the record |
| F10 | a listed parameter changes shape or dtype |
| F11 | the apply code raises after writing half of the change |
| F12 | a change containing NaN or infinity |

**Repeatability:** each genuine intervention is applied 3 times on the same copy, going back each time; the digest
after must be the same each time.

## 3. How it is judged

- **Passed** if: all of G1 to G6 are accepted (25 + 1 + 1 + 6 + 6 + 1 = 40 applications, plus the 2 reload
  checks), every way back is exact (all digests and the probe digest), every repeat gives the same digest, and
  every fault applicable to an intervention is refused with the model identical to before afterwards.
- **Failed** if one genuine intervention is refused or one fault passes. A refusal of a genuine one is not "fixed"
  by loosening the check: the cause is found and reported, and the decision on a new attempt goes to the owner.
- The time a check adds to one application is measured and reported (no limit set: there is no earlier number to
  set it from).
- The study runs once on this computer and its raw output is committed. G1 to G3 come from files in git; G4 and G5
  from adapters that are on this computer but not in git (`benchmarks/**/runs/` is ignored). Their digests are
  recorded with the results, so the run can be repeated only where the same files exist.
- Afterwards a test in the suite keeps it holding: the same checks and faults on a small network built in the test,
  everywhere, and on G1 to G3 where the base model is downloaded (skipped otherwise, with that reason).

## 4. What it cannot show

- Anything about behaviour: an edit that changes only one row can still change every answer.
- That the record is the same on another computer or with another torch version. Element-wise edits (ROME, MEMIT)
  should be; a merge that multiplies matrices may not be, and would then be refused there. That is safe but would
  look like a false refusal. The record names its environment so the cause can be seen.
- Anything about who made the intervention, or whether it should be deployed.

## 5. Costs and limits

- CPU only, this computer. Hashing the 0.5B model (about 2 GB) once per check is expected to take seconds; it is
  measured, not assumed.
- No model tokens, no paid computing, no new download, no training, no change to a frozen file or a pinned
  checkpoint. The frozen editor `experiments/personalization/weight_edit.py` is used as it is, not changed.
- Negative results are reported like positive ones. A check that cannot be made is `null` with a reason, never zero.
