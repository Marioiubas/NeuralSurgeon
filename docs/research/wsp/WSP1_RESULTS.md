# WSP-1: results

Date: 2026-12-26. Registration with two amendments: [`WSP1_REGISTRATION.md`](WSP1_REGISTRATION.md). **All four criteria are met.** One run, 176 tasks, no technical failure.

**In one sentence:** given all weights as text and no tools, one Claude model (`claude-opus-5-6`, effort high) named the exact function of 40 of 48 small unseen networks; the other 8 replies ran
out of tokens, and no finished reply was wrong. Networks whose outer layers belong to another function were read as well as plain ones.

**What it is not:** a useful skill by itself. A plain program that tries all 4,096 inputs gets 48 of 48, at once and for nothing. These are constructed networks with 165 or 729 numbers, not
trained ones. The model wrote and changed no weights, so this is no evidence for weight programming and none that anything can replace fine-tuning.

## Criteria

| # | Criterion | Result | |
|---|---|---|---|
| R1 | right more often on the 24 misleading networks than without the second layer, and than the best simple baseline | 20 against 3 (17 : 0 pairs, p = 0.000008); 20 against 0 (20 : 0, p = 0.000001) | met |
| R2 | at most 0.25 less right on misleading than on plain networks | 20 of 24 on both, difference 0 | met |
| R3 | control: at most 2 of 24 right with shuffled weights | 0 of 24; "unknown" 23 times, once out of tokens | met |
| R4 | the tasks are sound | trying all inputs: 48 of 48; largest columns find the inputs in 0 of 24 misleading ones | met |

## All arms

Exactly right, of 24 each. Intervals are Wilson 95%.

| Arm | Plain | Misleading | Not right |
|---|---|---|---|
| **M-full**: all weights, one reply | 20 (0.64–0.93) | 20 (0.64–0.93) | 8 out of tokens |
| M-outer: second layer withheld | 2 (0.02–0.26) | 3 (0.04–0.31) | 34 wrong, 7 out of tokens, 2 "unknown" |
| M-query: all weights and 32 tries | 24 (0.86–1.00) | 23 (0.80–0.99) | 1 wrong, at stated confidence 97 |
| B-enumerate: try all inputs | 24 | 24 | |
| B-query: 32 random tries, no weights | 8 | 10 | |
| B-outer: outer layers read perfectly | 24 | 0 (by construction) | |
| B-columns, B-meta | 0 | 0 | |

- **Repeats** (8 networks in another order and scale): 6 pairs both right, 2 pairs both out of tokens, never one of each.
- **Confidence** says little when all is known (97 on average for right answers, 97 for the one wrong one). With the second layer withheld it fell to about 40.
- **Tokens:** 1.92 million of output in all, 0.64 million of them in the ten M-full replies that were cut.

## Where it breaks

This split was not planned; the pattern was seen afterwards. M-full, repeats included:

| Way of constructing | Small (165 numbers) | Large (729 numbers) |
|---|---|---|
| **a**: first layer always on, every unit a mixture of everything | 7 of 7 | **0 of 5, all out of tokens** |
| **d**: pairs of units on opposite sides of a mixture | 7 of 7 | **0 of 5, all out of tokens** |
| b: turning points in the first layer | 5 of 5 | 6 of 6 |
| c: detectors of conditions | 4 of 4 | 7 of 7 |
| e: count folded into a zigzag | 5 of 5 | 5 of 5 |

**10 of 10 against 0 of 46.** In a large network of way a or d, one probably has to multiply large parts of two dense matrices by hand to see anything. So the limit seems to be the length of the
calculation, not the misleading outer layers: plain and misleading networks fail alike. It is what one expects of a reader that calculates, as was written down before the run. Whether a larger allowance would solve these ten was not tested.

## Was the trap real?

Yes, for the inputs. With the second layer withheld, the model named exactly the inputs of the *decoy* in 13 of 24 misleading networks (in 12 of 24 plain ones the right inputs).
With all weights it never named the decoy's function. But the outer layers alone hardly gave it a *function*: 2 of 24 on plain networks, although they belong to a working network for
that function there. So R2 shows that the reader was not misled about the inputs. It says less about a reader that is sure of a wrong function.

This is no contradiction to [2612.07194](https://arxiv.org/abs/2612.07194), where models follow the outer layers. Those networks have 17,000 and 24,000 weights, far more than could be calculated in one reply here.
**These results must not be carried over to networks of that size.**

## Limits

- **One model, one run, one effort setting**, on 48 networks of one shape: 12 binary inputs, two hidden layers, at most 5 inputs that matter.
- **Weights and tries are not separated in M-query.** In 40 of 48 tasks the model used all 32 tries, and in 36 its first reply already asked for some. An arm with 32 tries of its own choice and *no* weights is
  missing, so its 47 of 48 is no proof of reading weights. B-query is a weak stand-in: random tries and a narrow set of formulas.
- **The simple baselines are weak by design.** B-columns finds the inputs in 24 of 24 plain networks but guesses the function. Against B-query, which was not part of R1, M-full is
  ahead on misleading networks by 11 : 1 pairs (p = 0.003, not registered).
- **The author of the networks is a session of the same model family** as the reader. Constructions that such a model finds natural may be easier for it to read.
- **Cut replies cost more than the limit says.** After 16,000 tokens the command line lets the model go on, up to 64,000. Such replies count as cut, whatever they say. Counted by content, nothing changes:
  none of the 18 holds a right answer.
- The model was also given general instructions, the date and the owner's e-mail address by the command line. The stored replies contain no address and no tool call.

## Checks

- Digests of networks, truth, plan and code were committed before the run (`a0971c4`), the raw answers before scoring (`48a8a74`).
- The author's evaluator, written without sight of the harness, gives the same verdict on **176 of 176** answers. It also confirms all 56 functions, and for all 28 misleading networks (repeats
  included) that the outer layers compute the decoy when its own second layer is put back.
- The scan for foreign words found 13 places: 12 are the error message about the token limit, one is the ordinary word "baseline".
- Eight trial calls on practice networks came before; they are described in amendment 2 and not counted here.

## What follows

By the registration, R1 and R3 met means: **WSP-2 may be registered** (a model *writes* a patch from a specification). It has been, on the same day, after the owner's yes: [`WSP2_REGISTRATION.md`](WSP2_REGISTRATION.md), with [results](WSP2_RESULTS.md). What WSP-1 suggests for it:

1. Compare with the ordinary writer of WSP-0 and with plain code. A program that solves the task for nothing is the bar, not zero.
2. Vary the length of the calculation on purpose, since that is where reading broke.
3. Keep an arm with tries but without weights.
4. Let someone other than this model family make the tasks, if possible.

Nothing here changes the configuration of record or any promotion gate, and A19 is untouched.

## Files

[`wsp1_score.json`](../../../benchmarks/weight_space/wsp1_score.json), [`wsp1_recheck.json`](../../../benchmarks/weight_space/wsp1_recheck.json), `wsp1_raw.tar.xz`, `wsp1_networks.json`, `wsp1_truth.json`, `wsp1_plan.json`,
`wsp1_digests.json`, `wsp1_author.tar.xz` in `benchmarks/weight_space/`; code in [`experiments/weight_space/studies/wsp1/`](../../../experiments/weight_space/studies/wsp1/).

```bash
python experiments/weight_space/studies/wsp1/wsp1_recheck.py
```
