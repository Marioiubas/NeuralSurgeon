# WSP-3: results

Date: 2026-12-26. Registration with its amendment: [`WSP3_REGISTRATION.md`](WSP3_REGISTRATION.md). **D1, D2, D3, D4 and D6 are met; D5 is not met, which means undecided.** One run, 168 conversations, no technical failure.

**In one paragraph:** given all weights and the wanted functions, without tools, one Claude model (`claude-opus-5-6`, effort high) was right on **72 of 72** small unseen networks. It repaired all 24 that can be repaired, left all 24 healthy ones alone, and called all 24 impossible requests impossible.
**This is a finding about the model and not a useful tool, because ordinary code does the same job completely.** An exact scan is right on 71 of 72 in 46 seconds for all of them together, *proves* its answers for changes of one number, and finds the last repair when it gets 38 seconds for it. The networks have 140 numbers, are constructed
and not trained, and all 256 inputs can be checked. Nothing here says that a model can repair a language model or replace fine-tuning.

## Criteria

| # | Criterion | Result | |
|---|---|---|---|
| **D1** (primary) | repairs more with all weights than with the other layer withheld | 24 against 7 of 24 (17 : 0 pairs, p = 0.000008) | **met** |
| D2 | tells healthy, repairable and impossible apart | "nothing is wrong": 24 of 24 healthy, 0 of 48 others; "impossible": 24 of 24 impossible, 0 of 24 repairable (both p < 0.000001) | met |
| D3 | at most 2 changes where none is right | 0 of 48 | met |
| D4 | lower end of the 95% interval at least 0.80 | 72 of 72, interval 0.95 to 1.00 | met |
| D5 | the result of an ordinary test helps | 24 against 24 (0 : 0) | **not met: undecided.** Nothing was left to improve |
| D6 | the tasks are sound | author's repairs 24 of 24; all 64 groups proven that had to be; B-odd 2 of 24; random changes 0.25% | met |

## All arms

| Arm | Repairable (24) | Healthy (24) | Impossible (24) | All |
|---|---|---|---|---|
| **M-read**: all weights | 24 | 24 | 24 | **72 of 72** (0.95–1.00) |
| M-part: the other layer withheld, best guess asked for | 7 | 18 | 6 | 31 of 72 (0.32–0.55) |
| M-tested: all weights and the result of a test | 24 | | | 24 of 24 (0.86–1.00) |
| **B-scan**: exact scan, ordinary code | 23 | 24 | 24 | **71 of 72** (0.93–1.00) |
| B-odd: most unusual number gets the best value | 2 | | | 2 of 24 |
| B-constant: always the same answer | | | | 24 of 72 |

- **The difference between M-read and B-scan is one task** and means nothing.
- **M-part had no secret to fall back on.** It said "nothing is wrong" in 37 of 72, which gives it 18 healthy networks by default. It repaired 7 of 24, all at the faulty place: some faults can be seen in their own layer, as the author's notes had warned. This is why D1 compares with this arm and not with zero.
- **Where M-read changed something:** in 18 of 24 at the number that had been changed, in 6 elsewhere, which is as right. No change was refused.
- **Confidence:** M-read gave 93 to 99, always right, so it was never tested on a wrong answer. M-part gave 27 to 95. Twice it was not right with 90 or more.
- **Tokens:** 1.18 million of output in all, of 4.0 million allowed. M-read took 1,600 to 20,100, in the middle 5,000. No reply of M-read or M-tested was cut; 5 of M-part were.
- **What it does:** the replies that were read reduce the network to a formula, compare it with the wanted one, and argue from single inputs. For three numbers in layer 2 they name two inputs which look the same to the first layer. **Only the verdicts were judged, not the arguments.** The arguments call themselves worked out by hand.

## The expectation was partly wrong

Written down before: D1, D2 and D3 met, D4 not; most failures cut replies, above all on healthy networks; rare faults sometimes missed; D5 undecided.

- **D4 is met, and there was no failure at all.** After the trial the amendment said that this might happen, and left the expectation as it was.
- Healthy networks were not the longest but the shortest (4,500 tokens in the middle, against 5,200 for repairable and 6,200 for impossible ones).
- Rare faults (at most 24 of 256 inputs wrong) were found in 12 of 12.

**Compared with WSP-2** (29 of 36, 7 cut) this looks like a jump. It is not evidence of one: the limit was 24,000 tokens and not 16,000 (two replies here were longer than 16,000), and one to three numbers had to be changed and not a new function written.

## What follows, as registered

- **D1 and D3 are met: the line of small networks is finished.** A further study of this kind with this model would say little: there is no room above 72 of 72.
- **WSP-4 (pretrained models) may be *planned*, but this result does not support it.** A language model has millions of numbers and no complete test, and nothing here was that large. WSP-4 would need its own reason, and the negative results of Campaign III on weight surgery are the starting point.
- **D5:** "test first, then ask" is not shown to help. It is not shown to be useless either.
- **Every change still needs a complete check.** With 0 of 48, a true rate of wrong changes of up to 7% is possible (95%).
- Nothing changes in the configuration of record, a promotion gate or A19.

## How far this can be trusted

- **A perfect score calls for suspicion,** so it was looked for a way around. Every reply is a single first attempt of the named model without a tool call. The request has the same words in all three groups; a test checks that. 26 surface features together guess the three groups in 0 of 72 cases, 14 others that were not used for choosing the tasks in 17 of 72.
  Without the other layer the same model falls to 31. What remains is that the model calculates.
- **Tasks:** made by a separate AI session that saw only the format page. It is of the same model family as the model under study, which may make the constructions easier for it. Tasks by a person or another model family were not tried.
- **The groups are proven** for 64 of 72 by two exact scans, written without sight of each other; they agree on all 1,496 places. The other 8 are repairable, which the author's repairs show.
- **Order:** harness and amendment (`0ee7c73`), then digests of tasks, truth, code, plan and B-scan's result (`81cb71d`), then the raw answers before scoring (`20af4fb`).
- **Two judges:** the author's evaluator gives the same verdict on all 168 answers, and all digests are unchanged ([`wsp3_recheck.json`](../../../benchmarks/weight_space/wsp3_recheck.json)).
- **Isolation:** no tool call, no address. A search for words about this study found "baseline" in six replies, each time in its ordinary meaning. The command line shows the model the owner's e-mail address and the date; that cannot be switched off.
- **After the run, not registered:** the longer search for the one repair that B-scan had missed ([`wsp3_after_run.json`](../../../benchmarks/weight_space/wsp3_after_run.json)).
- One model, one effort, one run, one kind of network. 72 tasks from four ways of constructing are not 72 independent kinds.

## Files

[`benchmarks/weight_space/`](../../../benchmarks/weight_space): `wsp3_tasks.json`, `wsp3_truth.json`, `wsp3_plan.json`, `wsp3_digests.json`, `wsp3_scan.json`, `wsp3_raw.tar.xz` (every reply), `wsp3_score.json`, `wsp3_recheck.json`, `wsp3_after_run.json`, `wsp3_author.tar.xz` (the author's generator, check and notes). Code: [`studies/wsp3/`](../../../experiments/weight_space/studies/wsp3).

```bash
python experiments/weight_space/studies/wsp3/wsp3_recheck.py
```
