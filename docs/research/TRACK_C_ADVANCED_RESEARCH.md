# Track C: advanced research (plan)

Date: 2026-12-30. Status: **two first studies approved by the owner on 2026-12-30.** C2's structural part has
**passed** ([results](../../experiments/track_c/C2S_RESULTS.md)); C1 is **not passed**
([results](../../experiments/track_c/C1_RESULTS.md)): 0.5B and 4B passed, 1.5B did not. The other three are proposed. It takes about a fifth of the effort; the
rest goes to the product (security review of promotion and rollback, a stable run format and Python API).

Each question below has a first study that is small, can fail clearly, and is registered before it runs,
in the way of the earlier studies. **None starts without the owner's go-ahead.** The table says what each
needs that only the owner can allow: model tokens (with an exact limit), paid computing, a new download,
training a baseline, or lifting the hold on fine-tuning.

## What this repository already knows

| Topic | Measured here | What follows |
|---|---|---|
| Interpretability | Activation patching on Qwen2.5-0.5B found a planted edit where it was (recovery 0.997), and showed that an in-context fact travels through many attention heads in layers 20–22, not one site (5 h on CPU). Steering lost to a good prompt twice. Reading constructed networks worked for a model (WSP-1), editing real ones did not beat a prompt (WSP-4: 54.5% against 86%). | Methods find things in small models. Nothing shows that what they find is more useful than a plain baseline. |
| Constrained interventions | The WSP patch executor changes only the listed weights and goes back exactly (118 of 118 edits; digests restored). | That is a guarantee about **which weights** change, not about **behaviour**. |
| Modular architectures | A similarity gate is not a boundary between tenants; routing to one memory per tenant is (WS5, WS5b). One adapter per business did not transfer a skill (WS2). | Routing is the safe default. Merging is untested here. |
| Training recovery | In small invented worlds: no single response fits all faults (ANR-1); a chooser beat habits by too little (ANR-2); the snapshot with the lowest held-out loss is as good as a special check (CKP-2). | Nothing is known for language models or for real faults. |
| Hardware | None. | |

## What others report (abstracts read on 2026-12-30)

- **Sparse autoencoders:** their features match those of autoencoders with random parts in interpretability, probing and causal editing ([2602.14111](https://arxiv.org/abs/2602.14111)); a rebuttal finds them close to LoRA for steering once features are chosen with supervision, still behind prompting ([2605.31183](https://arxiv.org/abs/2605.31183)). The field disagrees, and models above about 9B are rarely tested.
- **Cheap localization:** attribution patching approximates activation patching with gradients ([AtP\*, 2403.00745](https://arxiv.org/abs/2403.00745), title checked, not read).
- **Certified edits:** proofs that disabling a circuit removes one skill and keeps another over a whole input region, from toy networks to a small transformer, and a proof that no finite test can show removal ([2610.03502](https://arxiv.org/abs/2610.03502)); repair beyond the last layer as a quadratic program, with guarantees as long as a linear approximation holds ([WARP, 2604.00938](https://arxiv.org/abs/2604.00938)); blockwise surrogates with bounds composed in Lean 4, on models up to 3B, for the prompts evaluated ([BlockCert, 2511.17645](https://arxiv.org/abs/2511.17645)).
- **Composing adapters:** merging or routing LoRAs often fails to combine knowledge from separate datasets ([2506.13479](https://arxiv.org/abs/2506.13479)); on an audited set of four 8B adapters, naive merging lost 10.5 points on GSM8K, task arithmetic at 0.5 stayed within a standard error, and adapters that fail basic checks inflate the measured damage ([2611.10684](https://arxiv.org/abs/2611.10684)).
- **Recovery in real training:** hardware faults that nothing reports cause spikes, NaN and lasting drift; recomputing the last step on detection helped at 60M to 1.3B ([2604.00726](https://arxiv.org/abs/2604.00726)); in 7,664 runs with simulated permanent GPU faults, the loss can look normal while the weights drift away ([LLM-PRISM, 2604.10390](https://arxiv.org/abs/2604.10390)).

## The five first studies

### C1. Does cheap localization agree with exact localization as models grow?

Exact patching took 5 hours for 0.5B on this computer. At 1.5B and 4B it takes longer (timed step: about 18 and 30
minutes per fact, against 5 at 0.5B), so any
interpretability at a realistic scale here needs a cheaper method. The question that decides whether that is possible:

- **Question:** on the WS2 tasks (planted edit, in-context fact), does attribution patching pick the same sites as exact
  patching, at 0.5B, 1.5B and Qwen3.5-4B (all already downloaded)?
- **Measure:** overlap of the 10 best sites, and rank correlation over all sites; exact patching on a fixed sample of
  sites where the full sweep does not fit. The planted edit must be found by both, or the comparison is void.
  The registration narrows the main overlap to attention and MLP sites, because residual-stream sites are
  near-ties, and gives the reason.
- **Pass:** overlap at least 7 of 10 at every size. **Stop:** below 5 of 10 at 1.5B: then cheap localization is not
  trustworthy here, and C1 ends.
- **It would not show** that a site *explains* a behaviour, or that knowing it helps anything. That would be a
  second study, against a prompt, as WS3 did.
- **Needs:** CPU only; no tokens, no download, no training. First a timed step to plan the run.

### C2. Which guarantees can an intervention carry?

Two levels, kept apart:

1. **Structural, for every intervention the registry holds** (engineering, can start without a study): the set of
   changed parameters, a bound on the size of the change, the digest before and after, and an exact way back,
   checked when it is applied. WSP's executor already does this; the registry does not demand it.
2. **Behavioural, a research question:** on the small constructed networks of WSP-3 (exact truth known), can sound
   bound propagation prove that an edit leaves the outputs unchanged on a stated input region?
   - **Measure:** share of edits with a proof that is not empty; and the cases where 10,000 random tests pass while
     the proof fails, or the reverse. Per [2610.03502](https://arxiv.org/abs/2610.03502), tests passing while the
     proof fails is expected; the count says how often.
   - **Pass:** a useful proof for at least half of the edits that truly keep the region. **Stop:** below a quarter.
   - **It would not show** anything for language models: these are ReLU networks of a few hundred weights. BlockCert's
     certificates hold for the prompts evaluated, not for regions; that is a weaker kind.
   - **Needs:** CPU only; possibly one new dependency for the bounds (to be checked for its license first).

### C3. When does composing modules work?

- **Question:** two adapters, each trained on one skill of the WS2 task family; requests that need one of them or both.
  Compared: routing to one, task arithmetic, both active, the base with the skills described in the prompt, and
  retrieval. Adapters are first checked as [2611.10684](https://arxiv.org/abs/2611.10684) suggests (same base, change
  not near zero).
- **Pass:** a composition beats routing on the requests that need both, without losing on those that need one.
  **Stop:** if it loses on single-skill requests, routing stays the rule.
- **Needs:** **training two adapters, which the hold on fine-tuning does not allow.** It stays blocked until the
  owner lifts that hold for it. If existing adapters happen to have the right split, it could run without training;
  that has not been checked.

### C4. Do the recovery habits hold for a small language model?

This is a new question, not ANR-3 (which is not proposed): do the two habits that came out of ANR-2 and CKP-2 still
hold when the network is a language model?

- **Question:** a small decoder (tens of millions of weights) trained from zero on WikiText-2 (already downloaded),
  with faults injected: a learning-rate spike, bad batches, bit flips in a weight or a gradient (as in the hardware
  studies above), dead units. Responses: last snapshot, the snapshot with the lowest held-out loss, recomputing the
  last step, NeuralSurgeon's detectors plus `reinit_dead`, doing nothing.
- **Measure:** lost steps and final held-out loss, as in ANR-2; and whether a run whose loss looks normal has weights
  far from a clean run (the warning of LLM-PRISM).
- **Pass:** a rule fixed on practice faults is within a stated margin of the best response on new kinds of faults.
  **Stop:** if no response beats "last snapshot" by the margin, the recommendation stays the habit.
- **It would not show** anything about runs on many machines, or about real hardware faults.
- **Needs:** **training a baseline, which the owner approves separately.** On this computer each run will take hours
  (not measured; a timed step comes first). Realistic size needs paid GPUs, which is a further approval.

### C5. An instrumentation interface for Talos

Talos (a private processor project of the owner) is planning to train a small model with its 4-bit weights in place,
to win back quality lost to rounding. Its engines already count clock cycles and values read. Nothing connects them
to NeuralSurgeon.

- **Proposal, no code:** a naming rule for what such hardware or its exact integer model reports, written through
  the existing `ns.log`. No change to the run format: new scalar keys are allowed in format 1.
  - `hw/<layer>/<counter>`: per layer and step, e.g. clock cycles, values read, values skipped.
  - `quant/<layer>/<measure>`: e.g. the RMS difference between the float and the integer output of a layer.
  - units and the version of the specification in `meta=`.
  With that, the run UI, `matrix()` and the detectors see hardware counters next to the statistics of training.
- **First question, if Talos takes it up:** while it trains with small weights in place, do NeuralSurgeon's per-layer
  statistics (`absmax`, `sat_frac`, update size) point to the layers whose rounding error costs the most quality?
  Measured against an ablation that restores one layer at a time to full precision.
- **Needs:** a decision in the Talos project, which this plan does not make and no session here may change. The
  model it names is not downloaded here. Nothing has run on real Talos hardware; its counts come from simulation.

## Order and limits

| Order | Study | Needs approval for | Tokens |
|---|---|---|---|
| 1 | C2, structural part: **passed** | done | none |
| 2 | C1: **not passed** ([results](../../experiments/track_c/C1_RESULTS.md)); 0.5B and 4B passed, 1.5B not (AtP found 1 of 6 planted edits) | done | none |
| 3 | C2, behavioural part | registration; a new dependency | none |
| 4 | C5 | a decision in Talos | none |
| 5 | C4 | training a baseline; later paid computing | none |
| 6 | C3 | lifting the fine-tuning hold | none |

**Queued next workstream (owner, 2026-12-31): looped transformers.** It starts after C1 is written up. The first
step is reading only: a literature review of looped (weight-shared, recurrent-depth) transformers and how they bear
on this repository's interpretability, intervention and modular-architecture questions. Then a plan with
questions, costs and pass marks, for the owner to approve. No download, training or paid computing without a
separate go-ahead. Reading done on 2026-12-31: `LOOPED_TRANSFORMERS_REVIEW.md` (58 abstracts, three proposed
studies L1–L3). Ouro-1.4B is downloaded and vendored (owner). Registered on 2026-12-31 (owner, "Register L3
then L1"): [L3](../../experiments/looped/L3_REGISTRATION.md), the loop count in the structural certificate, and
[L1](../../experiments/looped/L1_REGISTRATION.md), whether a ROME edit in Ouro holds at other loop counts. Both are built
(owner, "Build and run both"). L3 **passed** ([results](../../experiments/looped/L3_RESULTS.md)): on Ouro-1.4B an edit certified at
4 loops is refused at 2 or 8, 30 of 30 genuine applications were accepted and 8 of 8 faults refused. L1 ran and is **invalid**, with no verdict ([results](../../experiments/looped/L1_RESULTS.md)): the frozen probe generates in padded batches, and in the vendored Ouro code that is wrong from the second token on at 2 or more loops. What stands: every revert matched, perplexity changed by at most 0.2 % at every loop count, and the editor's key from the last loop adds about half of the intended change in the first loop. The owner chose unseen facts: [L1b](../../experiments/looped/L1B_REGISTRATION.md), the same study with one-at-a-time generation on test facts 21–40, ran and is valid ([results](../../experiments/looped/L1B_RESULTS.md)): H1 fails (at the trained 4 loops the edit takes on 16 of 20 facts, paraphrase 0.45, and the neighbour prompts change in 94 %), H2 breaks for both edit arms (at 1 loop efficacy falls to 0.05 and 0.10; with more loops it falls by at most 0.25), H3 mixed (at 1 loop the fact in the prompt is lost too; at 2 loops it is kept). [L2](../../experiments/looped/L2_REGISTRATION.md), C1's AtP-against-exact question on Ouro with sites per layer and loop, is registered, not built.

None of them needs a language model to write anything. Where a hidden set should come from a separate session, as
before (about 100,000 to 200,000 tokens each time so far), that is asked for separately, with an exact limit.

Rules that stay: a negative result is reported like a positive one; failed or skipped metrics are `null` with a
status, never zero; nothing is promoted; no pinned checkpoint is changed; a seen test set is not adjusted, a new
one is registered.
