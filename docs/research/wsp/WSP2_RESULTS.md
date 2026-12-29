# WSP-2: results

Date: 2026-12-26. Registration with two amendments: [`WSP2_REGISTRATION.md`](WSP2_REGISTRATION.md). **V1, V3, V4 and V5 are met, V2 (reliable) is not.** One run, 156 tasks, no technical failure.

**In one sentence:** given the weights and a wanted function, without tools and without trying, one Claude model (`claude-opus-5-6`, effort high) named a completely right change for 29 of 36 small unseen networks; the
other 7 replies ran out of tokens, and no change that it gave was wrong.

**An ordinary program is better.** A general least-squares search with access to the network solves 34 of 36, half of them in under a second, among them all 29 that the model solved. So this is a finding about the model and not a useful tool. The networks
have 140 numbers, are constructed and not trained, and nothing here says that a model can change a language model or replace fine-tuning.

## Criteria

| # | Criterion | Result | |
|---|---|---|---|
| **V1** (primary) | right on more tasks than with the weights of another network, and than random patches on every length | 29 against 0 (29 : 0 pairs, p < 0.000001); random 0 of 36,000 | **met, but see the control below** |
| V2 | lower end of the 95% interval at least 0.80 | 29 of 36, interval 0.65 to 0.90 | **not met** |
| V3 | at most 3 wrong patches with confidence of 90 or more | 0 | met |
| V4 | tries with weights better than tries without the first layer | 30 against 11 (19 : 0, p = 0.000002) | met, **but not as it was meant**, see below |
| V5 | the tasks are sound | author's patches 36 of 36, no change 0, other network 0, random 0 | met |

## All arms

| Arm | Short | Middle | Long | All 36 | Not right |
|---|---|---|---|---|---|
| **M-write**: weights, one reply | 12 | 9 | 8 | **29** (0.65–0.90) | 7 out of tokens |
| M-other: weights of another network | 0 | 0 | 0 | 0 (0.00–0.10) | 24 "cannot", 12 out of tokens |
| M-tries: weights and 32 tries | 12 | 9 | 9 | 30 (0.68–0.92) | 5 out of tokens, 1 "cannot" |
| M-tries-blind: tries, first layer withheld | 5 | 6 | 0 | 11 (0.18–0.47) | 18 "cannot", 5 out of tokens, 2 wrong |
| **B-search**: general least squares (added before the run) | 12 | 12 | 10 | **34** | 2 not found in 60 s |
| B-solve: the ordinary program as registered | 5 | 2 | 0 | 7 | 29 not found |
| B-none, B-random | 0 | 0 | 0 | 0 | |

**Part A, a new network:** 12 of 12 right, with about 1,200 tokens each (B-solve 8 of 12: it stays within the allowed units on none of the four sums). As others have shown, writing into empty space is easy for such a model and proves no reading.

- **No damage:** in no answer of M-write is the wanted output right and the protected one broken. It is within 0.04 of the right value everywhere. It stays bit-identical in 21 of 29; in the other 8 it moves, but stays within the same 0.04. "Protected" here
  therefore means the function, not the bits.
- **Confidence** was 97 to 99 on all 29 finished answers, which were all right. So it was never tested on a wrong one. In M-tries-blind the two wrong patches came with 5 and 77.
- **Number of changes:** as many as the author's patch in 26 of 29, more in 3, never fewer.
- **Tokens:** 1.82 million of output in all. A right answer of M-write took 2,400 to 14,400, in the middle 7,900.

## Two arms did not do what they were made for

**1. The control with another network never gave a patch.** In 24 of 36 tasks the model said that the request cannot be met in the network that it was shown. In 12 it ran out of tokens. It was very probably right: B-search, run afterwards on the same 36
mismatched pairs with 60 seconds each, finds a patch for none, and in three of them the function needs an input that the network does not have at all (the model said "cannot" to all three). Most of its other answers call themselves an argument, not a proof.
So V1 is met against an opponent with an unsolvable task. That it declined is a sign of reading in itself, but the control does not show how far one gets by guessing. The better evidence is another pair,
**which was not registered for this purpose**: without the first layer, but with 32 tries and twice the tokens, the same model gets 11 of 36, against 29 with all weights and no try (19 : 1, p = 0.00002).

**2. The arm with weights and tries used no try, in none of 36 tasks.** So V4 compares reading with trying, not "both" with "trying". It does not show that the two together are better than reading. M-tries is in effect a **second run of M-write**, with a
longer prompt: 27 tasks right in both, 3 only here, 2 only there, 4 in neither. All differences are replies that ran out of tokens. The result of the first run is thus stable, except near the limit.

**The 11 tasks solved without the first layer** also say something: about a third of the tasks can be solved by using what the second layer already shows and measuring the rest. Reading the first layer is not needed for them. None of these is long.
A try answered only "0", "1" or "neither". That was changed after the trial and makes this arm weaker: with exact outputs the model had measured the whole withheld layer ([amendment](WSP2_REGISTRATION.md#amendment-of-2026-12-26)). **Withholding weights does not hide them from someone who may
change others and see exact outputs.**

## Where it breaks

All seven failures of M-write are replies cut at 16,000 tokens: 0 short, 3 middle, 4 long. By way of constructing (not planned as a criterion, 9 tasks each):

| Way | M-write | Middle number of tokens |
|---|---|---|
| **a**: every unit of the first layer always on, a mixture of all inputs | 5 of 9 | 14,400 |
| b: units in pairs that switch | 7 of 9 | 10,300 |
| c: some units hold conditions | 8 of 9 | 7,900 |
| d: some units are ramps of a count | 9 of 9 | 6,200 |

This fits WSP-1: the model calculates, and mixtures of everything need the longest calculation. With 9 tasks each it is a hint, not a proof. Whether more tokens would solve the seven was not tested.

**The expectation written down before** was: most short tasks right, few long ones; V1 met, V2 not. Long tasks went better than expected (8 of 12).

## What follows, as registered

- **V1 is met: WSP-3** (hidden faults, networks without a fault, impossible requests) **may be registered.** It has been, on the same day, after the owner's yes: [`WSP3_REGISTRATION.md`](WSP3_REGISTRATION.md).
- **V2 is not met: no patch of this model may be used without a complete check of all inputs.** For these networks that is possible. For a language model it is not.
- Nothing changes in the configuration of record, a promotion gate or A19.

**Recommended for WSP-3:** a control that has to give a patch (for example the right network with the first layer shuffled among its units, and no "cannot"); B-search as the opponent from the start; a mix of possible and impossible requests in the
same arm, since here the model declined all impossible ones that it finished and only one possible one with all weights in view; and tasks from another model family or a person.

## How far this can be trusted

- **Tasks:** made by a separate AI session that saw only the format page. It is of the same model family as the writer, which may make the constructions easier for it. That session also searched for shorter patches, minutes per task; B-search found none in a shorter length either. Both are searches, not proofs.
- **Order:** digests of tasks, truth, code, plan and B-search's result were committed with the frozen code (`333c5f7`), the raw answers before scoring (`9ebe3d4`).
- **Two scorers:** the author's evaluator, written without sight of ours, judges all 156 answers in the same way, and all digests are unchanged ([`wsp2_recheck.json`](../../../benchmarks/weight_space/wsp2_recheck.json)).
- **Changed before the run, after the trial:** what a try answers; and B-search was added when counts showed that B-solve was too weak. Both are in the amendments.
- **Isolation:** no tool call, no address and no word about this study in 320 replies; no call went over its limit. The command line shows the model the owner's e-mail address and the date; that cannot be switched off.
- One model, one effort, one run, one kind of network.

## Files

[`benchmarks/weight_space/`](../../../benchmarks/weight_space): `wsp2_tasks.json`, `wsp2_truth.json`, `wsp2_plan.json`, `wsp2_digests.json`, `wsp2_raw.tar.xz` (every reply), `wsp2_search.json`, `wsp2_other_search.json` (search on the mismatched pairs, after the run), `wsp2_score.json`, `wsp2_recheck.json`, `wsp2_author.tar.xz` (the author's generator, check, searches and notes).
Code: [`studies/wsp2/`](../../../experiments/weight_space/studies/wsp2).

```bash
python experiments/weight_space/studies/wsp2/wsp2_recheck.py
```
