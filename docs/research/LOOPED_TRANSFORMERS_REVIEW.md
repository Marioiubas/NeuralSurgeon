# Looped transformers: literature review and proposed studies

Status: **reading done; L3 and L1 registered on 2026-12-31 (`experiments/looped/L3_REGISTRATION.md`,
`L1_REGISTRATION.md`); L2 registered on 2027-01-02 (`experiments/looped/L2_REGISTRATION.md`), not built. L3 passed on 2027-01-01 (`experiments/looped/L3_RESULTS.md`); L1 ran on 2027-01-01 and is **invalid**: a generation fault in the vendored Ouro code above 1 loop broke its measurements, so it has no verdict (`experiments/looped/L1_RESULTS.md`). L1b, the same study with one-at-a-time generation on unseen facts 21–40, ran on 2027-01-01/02 and is valid: H1 fails (R at 4 loops: efficacy 0.80, paraphrase 0.45, neighbourhood 0.06), H2 breaks for both edit arms (both lose 0.65–0.75 efficacy at 1 loop), H3 mixed (`experiments/looped/L1B_RESULTS.md`).** Update 2026-12-31: the owner approved the
Ouro-1.4B download; it is downloaded at the pinned revision, its model code is vendored and checked
(`experiments/looped/ouro/`), and it runs under transformers 4.57.6 (see its NOTICE). Queued by the owner on 2026-12-31 as the next
workstream after C1. This page is research notes, not evidence: every claim about other work below comes from an
arXiv abstract read on 2026-12-31, not from the papers' full text, and none of it has been checked here.

## How the reading was done

- arXiv search pages and abstract pages (`arxiv.org/search`, `arxiv.org/abs`), queried for looped language models,
  recurrent-depth, looped transformers, and for editing, patching, attribution and interpretability in looped
  models. 58 abstracts were read: the foundations (2016–2025) and a selection of the 2026 work most related to this
  repository.
- The field is very active: a title search for "looped language models" returns about 50 papers from December 2026
  alone, most of them on serving speed (speculative decoding, KV caches), which is left out here.
- Model facts (licence, size, files) come from the Hugging Face API, metadata only; no weights were downloaded.

## What a looped transformer is

A block of layers is applied several times per token with the same weights, so the depth of computation is
decoupled from the parameter count. Common layouts: the whole stack looped (Ouro), or a prelude, a looped core and
a coda (Huginn, Dory, retrofits). The loop count is chosen at run time, and every loop can be read out through the
shared head, so one checkpoint behaves like a family of models of different depths.

Lines of work:

| Line | Examples (arXiv) |
|---|---|
| Foundations | Adaptive Computation Time 1603.08983; Universal Transformers 1807.03819; Deep Equilibrium Models 1909.01377; PonderNet 2107.05407; Looped Transformers as Programmable Computers 2301.13196; learning learning-algorithms 2311.12424; length generalization 2409.15647; Relaxed Recursive Transformers 2410.20672; Huginn, recurrent depth 2502.05171; Reasoning with Latent Thoughts 2502.17416; Mixture-of-Recursions 2507.10524; Ouro 2510.25741; HRM 2506.21734; tiny recursive networks 2510.04871 |
| Pretrained looped LMs, 2026 | Dory1.0-4B 2611.03998; Dory2.0 4B 2612.47240; ARLoop (fully open, 0.6B/1.2B) 2611.05234; looping a 700B MoE 2612.13385 |
| Retrofitting a dense model | Qwen2.5-0.5B-Instruct retrofit 2608.11233; Reprise 2612.48999; ReDAPT 2612.44397; post-training loops in hybrid 9B/27B 2612.36244; training-free inner looping of off-the-shelf models 2602.14759 |
| Overview | From parameter efficiency to inference-time scaling 2612.21644 |

## Findings that bear on this repository

### 1. Interpretability: what a loop computes

- **Loops mostly refine, they do not reason step by step** in pretrained looped LMs: a later loop keeps the top token
  and raises its probability for 42–68% of tokens and replaces it for 3–22%; gains saturate near the trained loop
  count (2612.25599). The state converges to a per-token fixed point, at different depths for different token
  types (2607.14427; also 2609.21383).
- **Removed features are repaired by the next loop.** With SAEs on Ouro-1.4B, removing a concept's features on the
  first pass leaves only 23% of the perturbation after the second, against 83% in a non-looped counterpart
  (2612.21288). Single-pass ablation and patching therefore underestimate how much a feature matters, and repeated
  removal is nearly additive.
- On algorithmic tasks, looped models advance through intermediate states gradually ("staircase", 2610.24135),
  states also carry their own computational status (2609.33144), and a frozen loop can be steered to different
  transitions by changing its entering state (2609.39892, with activation patching).
- **Depth does not close the compositionality gap** for real facts: in Ouro and Huginn each loop recomputes from
  prompt-prefix states rather than reusing the last position's state, and latent two-hop composition stays near
  zero where facts do not co-occur (2612.17704; also 2612.12889, 2612.15632).
- **Monitorability.** A last-loop KV cache lets a looped model carry hidden serial computation while writing filler
  text; a Jacobian lens recovers the hidden values (2612.32448).

### 2. Interventions, edits and unlearning

- **Unlearning is uneven across loops.** Facts unlearned at one supervised loop remain reachable at other loop counts;
  this holds in four of five families and for pretraining knowledge. Supervising a few early loops and one deep loop
  fixes it (2612.49111). The same "depth is a surface" finding holds for privacy (membership, unlearning, refusal
  under early exit; 2612.30129).
- **Safety depends on the loop count.** Running fewer loops removes refusal much faster than it removes capability
  (Ouro-1.4B-Thinking keeps 89% of GSM8K at half depth while harmful help rises 5.3×; 2610.15218). More loops
  than trained also break effective refusal while harmfulness stays decodable (2612.18672). Attacks transfer across
  depths; per-depth alignment methods exist (2610.10625, 2612.32260, 2612.32176). Safety neurons differ across loops
  despite shared weights, and later loops can restore refusal after an earlier-loop intervention (2612.26922).
- **Where to place an update.** A rank-one map between Ouro's two loops beats the same map before readout by about
  8.6 points on addition (2612.39444).
- **Weight-space attacks.** Frontier models acting as weight-space programmers remove RL-hardened safety in a 4B
  model; some can remove their own (2612.35476). This one is not about looped models, but it is the threat model
  for this repository's weight-space work.

### 3. Weight-space programming

- **Looped weight-space programming** (2612.41432): an LLM writes one algorithm step into a block's weights and the
  loop repeats it, solving Maze-Hard to 100% where gradient descent on the same architecture gets 0%. The authors
  suggest such written transformers as known solutions for testing interpretability methods.
- **WSP as compilation** (2612.46094): a deterministic compiler from Python to weights, with formally verified looped
  transformers (exact A*, a 3-layer RISC CPU) whose FFN rules can be decompiled.
- Both overlap with this repository's WSP-1 to WSP-4 studies. They also suggest a source of models whose correct
  mechanism is known exactly, which C1 lacked (C1 had only one planted edit as ground truth).

### 4. Composition, compression, training

- Copies of one looped model can exchange hidden states at loop boundaries without training; specialists fine-tuned
  apart still can (2612.16395, 2612.43807).
- Removing whole loops costs far less than pruning layers at equal saved compute (2612.20448). Looped teachers can be
  distilled into feed-forward students (2612.26865, 2612.34239).
- Truncated backpropagation with input injection is Halpern iteration, with a Lipschitz condition on SwiGLU
  (2611.31513).

## What this means here

1. **A site is (component, layer, loop, position)**, and a weight edit acts at every loop while activation patching
   acts at one. The WS2/C1 harness would need the loop index, and feature repair predicts that per-loop patching
   understates effects.
2. **The loop count is part of what is being certified.** Evidence at one loop count does not carry over to another
   (unlearning, safety, privacy above). The structural certificate (C2-S) records hooks and changed tensors, but
   not the loop count a model runs with. For a looped model, the probe, the evaluation and any promotion evidence
   would have to fix the loop count or cover every reachable one.
3. **C1's planted-edit result may get worse.** AtP missed the planted ROME edit at 1.5B. In a looped model the edit
   is applied once per loop and the loops repair perturbations, so a first-order estimate has more reason to
   diverge. This is testable.
4. **Fine-tuning is on hold here.** Retrofitting (2608.11233, Reprise, ReDAPT) needs training, so it is out until the
   owner lifts the hold. Training-free inner looping (2602.14759) and natively looped open models are allowed
   subject to the download approval below.

## Gaps found (searches of titles and abstracts only)

No paper turned up on **knowledge editing (ROME/MEMIT) in a natively looped LM evaluated across loop counts**, nor on
**attribution patching against exact patching in a looped model**. Searches: "knowledge editing looped language
model", "ROME editing recurrent depth", "model editing weight-tied recurrent transformer", "activation patching
looped transformer", "attribution patching looped". That is not a claim that no such work exists; it was a search
of arXiv titles and abstracts on one day, in a field publishing dozens of papers a week.

## Models available (metadata from Hugging Face, 2026-12-31)

| Model | Licence | Weights | Notes |
|---|---|---|---|
| `ByteDance/Ouro-1.4B` | Apache-2.0 | 2.87 GB | custom model code (`modeling_ouro.py`, needs `trust_remote_code`) |
| `ByteDance/Ouro-2.6B` | Apache-2.0 | 5.34 GB | same |
| `tomg-group-umd/huginn-0125` | Apache-2.0 | 15.65 GB | too large for this computer's 11 GB free disk |

Running a model's own code from its repository is a security-policy question for the owner. The safe form would be:
read `modeling_ouro.py` at a pinned revision, copy it into the repository under its licence, and load the weights
by digest without `trust_remote_code`.

## Proposed studies (for the owner; none registered)

**L1: editing a looped model across loop counts (main proposal).** In Ouro-1.4B, apply a ROME edit to the shared
block and measure efficacy, paraphrase and neighbour specificity at each loop count from 1 to 4 (trained) and 5 to
8 (extrapolated). Compare with an edit fitted at one loop only, and with the unlearning result (2612.49111) as the
expectation to beat. Pass marks fixed in a registration before any number is seen. Cost: one model forward is about
4 × a 1.4B pass. For 20 facts × 8 loop counts × a few prompts, about 1–3 h on CPU, plus about 1 h per edit for the
covariance, to be timed before registering.

**L2: C1 on a looped model, with a known mechanism.** Patching per (layer, loop) at two positions (the subject's last
token and the last token), not every position (as registered, task A uses the value tokens and the last token instead, following C1's results): 3 components × 24 layers × 4 loops = 288 batched passes of two
rows per fact (Ouro-1.4B has 24 layers and 4 trained loops), estimated well under 1 h per fact on CPU, to be timed
before registering. AtP against exact, the planted ROME edit as the positive control, and whether a
first-loop patch is repaired by later loops. It reuses the frozen C1 measures where they apply.

**L3: loop count in the run format and the structural certificate.** A small engineering change: record the loop
count (or the set of reachable ones) in the certificate's environment and in run records, and refuse a certificate
checked at another loop count. No model download is needed to build and test it on a tiny looped stand-in.

Recommended order: L3 (cheap, no download), then L1, then L2. L1 and L2 need the owner to approve the Ouro-1.4B
download (2.9 GB, Apache-2.0) and the handling of its model code.

## Limits of this review

- Abstracts only. Numbers quoted above are the authors' own and unchecked.
- Most of the 2026 papers are recent preprints with no independent replication yet.
- The search terms were chosen for this repository's questions; vision, robotics, diffusion and serving work was
  left out on purpose.
- No study is promised to work. The repository's rule stands: a negative result is reported as rigorously as a
  positive one.
