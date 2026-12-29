# Weight-space programming (WSP): plan, review and state

Date: 2026-12-26. This page is NeuralSurgeon's own plan. It follows a longer proposal by the owner, which also describes private repositories and is
therefore **not** copied here.

**The question:** can a general-purpose programmer, above all a language model, read, write or repair the weights of a network by explicit reasoning,
without gradient descent on the target? **The aim is a trustworthy answer, not a yes.**

## State

| Step | What | State |
|---|---|---|
| WSP-0 | ordinary program writes and repairs small known circuits | **run: 6 of 8 criteria met**, 2 of 27 possible repairs refused ([results](wsp/WSP0_RESULTS.md)) |
| Executor | strict check, copy-on-write, replay, exact way back | implemented and tested, not independently reviewed ([code](../../experiments/weight_space)) |
| WSP-1 | can a model *read* a small network it has never seen? | **done, 4 of 4 criteria met** with one Claude model: 40 of 48 networks read right, the other 8 ran out of tokens, none wrong. It calculates, and it fails where the calculation gets long ([results](wsp/WSP1_RESULTS.md), [registration](wsp/WSP1_REGISTRATION.md)) |
| WSP-2 | can a model *write* a change into an existing network, because it has read it? | **done, 4 of 5 criteria met** with one Claude model: 29 of 36 changes completely right, 7 out of tokens, none wrong; **not reliable enough** (V2), and an ordinary search gets 34 of 36 ([results](wsp/WSP2_RESULTS.md), [registration](wsp/WSP2_REGISTRATION.md)) |
| WSP-3 | finding and repairing hidden faults, refusing the impossible | **done, 5 of 6 criteria met** with one Claude model: 72 of 72 right (24 repaired, 24 healthy left alone, 24 impossible named), 31 of 72 with one layer withheld. Whether a test result helps is undecided. **Ordinary code does the same completely**, so the line of small networks is finished ([results](wsp/WSP3_RESULTS.md), [registration](wsp/WSP3_REGISTRATION.md)) |
| WSP-4 | writing facts into a real language model without a gradient search | **done, 2 of 6 criteria met; the primary one is not.** 25 facts at once: 0.545 right on new wordings, ROME 0.495 (not a proven difference), a prompt with the facts 0.86; only 46% of answers about other companies unchanged. **The line of editing real models ends here** ([results](wsp/WSP4_RESULTS.md), [registration](wsp/WSP4_REGISTRATION.md)) |
| WSP-5 and later | transfer, business tasks, several machines | **not started; closed with the line** (below) |
| Learned compilers | training of a compiler | on hold: needs the owner's explicit permission to train |

Unchanged: the configuration of record, the 0.90 bar, no fine-tuning, A19 (real e-mails), all promotion gates. Nothing here can promote anything.

## Closed on 2026-12-27

WSP-0 to WSP-4 are finished, and the owner has decided to close the line. All results stay as they are, the negative ones included.

| Learned | How sure |
|---|---|
| One Claude model can read, change and repair **small** networks by calculating: 40 of 48, 29 of 36 and 72 of 72 right, none wrong; the rest ran out of tokens | one model, one run each, networks made for the purpose, tasks by the same model family |
| Ordinary code does all of this as well or better, and for almost nothing | three studies |
| Facts written into a **real** language model without a gradient search: no proven gain over ROME from 2022, 31.5 points behind a prompt, and more than half of the answers about other companies changed | one method, 50 facts, two sizes of one model family |
| **Not tested:** a language model as the programmer of a real model | |

- **Spent, never to be used for tuning:** the hidden tasks of WSP-1, WSP-2 and WSP-3 and the 50 facts of WSP-4. A better method needs new tasks and a new registration.
- **Independent reproduction:** worthwhile first for WSP-4, because it carries the decision to stop. Someone else can check the scoring at once with `wsp4_recheck.py`; running it again needs a computer with the 0.5B model and a few hours. For WSP-1 to WSP-3 new tasks by a person or another model family would say more than a repeat. **None of this has been done.** All checks so far are ours.
- **Stays in use:** the strict patch executor, as a tested tool that is not independently reviewed.
- **What comes next** is programming at the level of whole tasks: [`CAPABILITY_COMPILATION_WORKSTREAM.md`](CAPABILITY_COMPILATION_WORKSTREAM.md).

## What already exists and is used again

| Need | Existing part |
|---|---|
| Canonical JSON, digests, content-addressed store | `neuralsurgeon/personalize/registry.py`. The executor has the same encoding, checked by a test, but does not import it, so that it runs with the standard library alone |
| Identity of a candidate for a real model | `neuralsurgeon/personalize/identity.py` (`neuralsurgeon.intervention/v1`) |
| Promotion contract, evidence manifests | `promotion.py`, `codeproof.py` |
| Closed-form editors to compare with | `Editor`, `Rome`, `Memit`, `Gated` in `experiments/personalization` |
| Transfer to independently trained models, isolation of gates | Campaign IV WS5 to WS5d |

No second registry, no cryptography of our own, no virtual machine, no new repository.

## What counts as WSP

An arm's label follows from what it was **allowed to see and do**, and the record of the run has to show it.

| Label | May use |
|---|---|
| `direct_no_feedback` | weights and a description of the wanted behaviour |
| `direct_bounded_feedback` | the same, and a fixed number of counted queries |
| `analytical_editor` | activations or known targets with a closed-form solution (least squares, ROME, MEMIT) |
| `gradient_adapter`, `trained_compiler` | gradients on the target, or a compiler that was trained |
| `deterministic_code`, `retrieval`, `prompt`, `activation_only`, `merge` | as named |
| `random_control` | none of it |

**The writer of WSP-0 is `deterministic_code`.** It tries every input and solves least squares. By this table it is not direct weight programming.
A search that is steered by the target's outputs is optimization too, whether or not a gradient is computed.

## Corrections to the proposal

1. **"Gated memory efficacy 0.69 at 50 facts" has the wrong label.** 0.69 is recall pooled over the kinds of questions. Efficacy at 50 facts was 0.96
   ([Campaign IV](CAMPAIGN_IV_RESULTS.md), WS5c).
2. **The starter's code and results were not attached**, so its numbers are not confirmed.
3. **WeightBench is missing from the prior work** ([arXiv 2611.18553](https://arxiv.org/abs/2611.18553)). It has 42 tasks in five tracks and is closest to this plan. Its
   authors report that agents read small networks and write control policies, but do not yet repair language models, and that the three Claude models
   score 0.49 to 0.50 on telling an impossible edit from a hard one, which they call essentially guessing. A new small benchmark of ours is worth little unless
   it asks something theirs does not. Here that is: networks whose outer layers mislead, exact truth, and stated chance for each task.
4. **Boundary layers are the strongest simple explanation.** [arXiv 2612.07194](https://arxiv.org/abs/2612.07194): the column norms of the first weight matrix name the relevant inputs in all ten
   Boolean networks studied, and five networks whose outer layers were kept while the rest changed are misread by all three models tested. [arXiv 2611.21449](https://arxiv.org/abs/2611.21449) reaches a
   similar view. Both are required reading for WSP-1 and shaped its design.

## Answers to the ten review questions

1. **Is the definition clear enough?** Only with the table above. "No gradient" is not enough, because least squares on activations and search by score
   would pass. The access has to be enforced and logged, not promised.
2. **Are the alternatives strong enough?** Not yet: add WeightBench, column norms, and the same model with the middle layers withheld.
3. **What can be proved, measured, or neither?** *Proved:* everything on a finite input domain that is tried completely; bit-identity of unwritten tensors; the
   way back; that no solution exists in a linear surface. *Measured:* behaviour of pretrained models, side effects, transfer. *Neither:* "nothing else changed" for
   a language model, or "the model understood the circuit" from a working edit.
4. **Can the existing manifest hold a weight program?** Yes, without a change: further artifacts (program, spec, record) can be listed beside the required
   delta and are checked by digest. It does need a tokenizer, chat template and library versions, so toy circuits do not fit; they use the executor's own record. A
   weight change cannot claim to be reversible by detaching.
5. **Where could the format write or leak something unintended?** Tied tensors, double writes, rounded numbers, names of tensors, free text in the
   program, and a spec made by the programmer. The first three are refused. The spec comes from the owner of the task. **Open:** the executor trusts the
   spec's list of tied tensors, and `producer` is free text of up to 200 characters. To be checked by someone else: the base digest, the count of changed numbers, protected outputs.
6. **The smallest useful experiment with a pretrained model?** One fact at a time, 25 facts, the 0.5B model, five arms on the same facts: direct program from weights
   only; ROME, whose value vector is found by gradient descent; the same ROME update with a wrong key; a random update of the same norm; the fact in the prompt.
   Direct writing is shown only if it beats the last two controls on unseen paraphrases. ROME winning would be the expected result.
7. **Does a program carry over better than a copied delta?** Others report yes for vision models ([WeightCode, arXiv 2611.25476](https://arxiv.org/abs/2611.25476)): programs kept 83 to 110% of their gain on five
   independently trained networks, and copied deltas nearly nothing. Those programs were chosen with feedback and use activations and labelled images, so this is not weight-only reading. WSP-0 says nothing on it.
8. **Are the costs fair?** Only if failed attempts, all tokens, queries and scoring count. For every task of WSP-0, plain code is cheaper and exact. For business rules
   and facts we expect plain code or retrieval to stay better; earlier campaigns found nothing against that.
9. **Which interfaces of other projects are usable?** Those that this repository already runs against, listed in [`NOETFORM_INTERFACE_NOTES.md`](NOETFORM_INTERFACE_NOTES.md). Nothing new was
   agreed, and no other repository was changed.
10. **What would justify going on, or stopping?** *On:* on networks with misleading outer layers a model reads better than every simple baseline **and** loses that when the
    middle layers are withheld. *Stop at small networks:* it does not. Then WSP-2 to WSP-4 with a model as programmer are not started. The executor stays useful in either case.

## Limits of the executor

It writes numbers at numbered places (`set_slice`, `add_delta`) in 32- and 64-bit files of at most 16 MB. It has no matrix operations, no factorized
updates and no adapter for a real model. Those come when an experiment needs them. It does not isolate a hostile process: it only never runs anything from
its input files.
