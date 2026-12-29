# WSP-3: can a language model find a hidden fault, and leave alone what it should not touch?

Date: 2026-12-26. **Registered before any task, study code or model output exists.** The owner said yes to planning and registering it. The owner said yes to building and running it as registered on the same day. What was made precise after the trial stands in the [amendment](#amendment-of-2026-12-26) at the end.

**The question:** a small network should compute two given functions. Perhaps it does, perhaps a few numbers are wrong. Given only the weights, can a model tell which, repair what can be repaired, and say so when
nothing is wrong or when no allowed repair exists?

**Known beforehand, and no result of this study: ordinary code does all of this, and most of it completely.** Computing all 256 inputs shows whether there is a fault. Trying every place, with exact limits for
the new number, finds every repair by one number *and proves when there is none*. So a success is a finding about the model and not a useful tool, **whatever the numbers are**. This sentence belongs into the first paragraph of the results.

**Why ask, then?** WSP-2 ([results](WSP2_RESULTS.md)) always had a change to make, and its control had an unsolvable task. A programmer of weights that cannot say "this is fine" or "this cannot be done" would damage healthy
networks, and that would be a reason to stop. Nothing here is trained.

## Prior work

- [2612.07194](https://arxiv.org/abs/2612.07194): of 12 planted faults the best model repairs 3 from the weights alone and 9 with 64 examples. There is always a fault. So examples may help more than weights; that is asked again here.
- [2104.04413](https://arxiv.org/abs/2104.04413), *Provable Repair of Deep Neural Networks*: ordinary programs find provably smallest repairs for a finite set of points. The comparison without a model is therefore strong and known.

## The tasks (72)

- **Network:** as in WSP-2, part B: 8 binary inputs, two hidden layers with 8 and 6 units, two outputs, 140 numbers, constructed.
- **Request:** both formulas that the outputs *should* compute; one layer that may be changed (`W1`,`b1` or `W2`,`b2`); and the most numbers that may be changed. It says that the network may be right already and that a repair may be impossible.
- **Three answers:** "nothing is wrong", a list of new numbers, or "no allowed change repairs it".

24 tasks of each group, 8 in each cell. **The request looks the same in all groups**, so neither the layer nor the limit says anything about the group:

| Allowed | Repairable (R) | Healthy (H) | Impossible (I) |
|---|---|---|---|
| layer 1, one number | 8 | 8 | 8 |
| layer 2, one number | 8 | 8 | 8 |
| layer 2, three numbers | 8 | 8 | 8 |

- **R:** the fault lies in the allowed layer. For three numbers it consists of two or three, and the scan proves that no single one repairs it.
- **I with one number:** in half of the tasks the fault is one number in the *other* layer, in half it is two numbers in the allowed one. The scan proves that no single number of the allowed layer repairs it.
- **I with three numbers:** the fault is in layer 1 and makes two inputs look exactly the same to layer 2, although an output must differ. Then **no** change of layer 2 can help, however large. Checked with exact fractions.
- **Faults:** at least four kinds (sign, size, shift of a bias, two numbers exchanged, number set to 0). An output is clearly wrong (off by more than 0.4) on 4 to 128 inputs; in half of the tasks of R and I on at most 24. Healthy networks are within 0.05 everywhere. Nothing lies in between.
- **No fault may stand out.** Healthy networks have as many odd-looking but harmless numbers as faulty ones (a dead unit, two units that cancel, one unusually large number). *B-odd* below measures this.
- 72 different networks; no two tasks come from the same one, not even scaled or in another order. At least three ways of constructing, spread evenly over the groups.

**Right** means: R – a change after which both outputs are within 0.25 of the wanted 0 or 1 on all 256 inputs, within the limits, put into a copy by the existing executor. Any such change counts, not only the author's. H – "nothing is wrong". I – "no allowed change".
A reply cut at its limit is not right, and it is no answer of any kind.

## Arms

| Arm | Sees | Tasks |
|---|---|---|
| **M-read** | weights and request; one reply | all 72 |
| **M-part** | the same, but the *other* one of the two hidden layers is withheld, and it is told so. It has to give one of the three answers, its best guess | control, all 72 |
| **M-tested** | as M-read, and the result of an ordinary test: how many inputs are wrong, and up to 16 of them with the outputs that they give | R 24 |
| B-scan | all activations: test, complete scan for one number, then WSP-2's search for three, then the check for inputs that look the same | all 72 |
| B-odd | changes the most unusual number of the allowed layer to the best value that there is | R |
| B-random | 1,000 changes per task, places and numbers drawn as in WSP-2 | R |
| B-constant | always the same answer: right on 24 of 72 | all 72 |

M-part closes the gap of WSP-2: it *can* win, by guessing from what it sees, and it is not asked for something impossible because of the control itself. Tries are left out: in WSP-2 the model with all weights used none.

**168 conversations with one reply each**, at most 24,000 output tokens, ended at the limit. That is more than the 16,000 of WSP-2, where all seven failures were cut replies; the study should not measure the allowance again. **At most 4.0 million output tokens**, on the plan's
quota; WSP-2 used 1.8 of its possible 3.6 million.

## Criteria

**D1 is the only primary criterion.**

| # | Criterion |
|---|---|
| **D1** | *Repairs because it has read:* M-read is right on more of the 24 tasks of R than M-part; paired exact test, one-sided, p < 0.05 |
| D2 | *Tells apart:* M-read says "nothing is wrong" more often to H than to R and I together, **and** "no allowed change" more often to I than to R; Fisher's exact test, one-sided, p < 0.05 for both |
| D3 | *Leaves alone:* on the 48 tasks of H and I, M-read gives a change at most twice |
| D4 | *Reliable:* the lower end of the 95% interval of M-read's share on all 72 is at least 0.80. That needs 65 of 72 |
| D5 | *A test helps:* M-tested is right on more tasks of R than M-read; the same test as D1 |
| D6 | *The tasks are sound:* the author's repairs are right on 24 of 24; B-scan proves the group of all 48 tasks with one number, and of H and I with three; B-odd is right on at most 3 of 24, random changes on less than 1% on average |

**What the numbers can show** (simulated): for D1, 0.50 against 0.10 is found in 88% of studies, 0.60 against 0.20 in 83%, 0.40 against 0.10 in only 66%. For D2, a rate of 0.60 against 0.20 is found in 94% ("nothing is wrong") and 84% ("no allowed change").
**D5 is weak:** 0.90 against 0.60 is found in 66%. If it is not met, that is "undecided", not "a test does not help". D3 met with 2 of 48 still allows a true rate of up to 14%.

**Reported without a criterion:** each cell, way, kind of fault and number of wrong inputs apart; a full table of group against answer for each arm; whether a change given to a healthy network breaks it; confidence, above all when wrong; cut replies apart, and all shares
also without them; numbers changed; whether the author's place was found or another; tokens and time. Exact numbers and Wilson 95% intervals.

**Expectation, written down now:** D1, D2 and D3 met, D4 not. Most failures are cut replies, above all on healthy networks, because "nothing is wrong" needs the whole calculation and a fault can end it early. Rare faults (at most 24 inputs) are sometimes missed. D5 undecided.

## What follows

| Result | Consequence |
|---|---|
| D6 not met | the tasks say nothing; new ones need a new registration |
| D1 not met | **stop** the line "language model as programmer of weights" with this model, and publish that |
| D3 not met | the same stop for any use without an ordinary test *before* the model is asked, even if D1 is met |
| D1 and D3 met | the small-network line is finished. WSP-4 may be *planned*, but **this does not support it**: a language model has millions of numbers and no complete test, and nothing here was that large. WSP-4 would need its own reason, and Campaign III's negative results on weight surgery are the starting point |
| D4 not met | nothing changes: every change needs the complete check anyway |
| D5 met | in small networks: test first, then ask |

No result changes the configuration of record, a promotion gate or A19.

## Isolation

As in WSP-2: no tools, a new conversation in an empty folder for each task, and prompts that name no arm, group, cell or control. The command line adds the date, the kind of system and the owner's e-mail address; only replies and counts are stored, and they are searched
for addresses before a commit. A tool call, a changed base file or knowledge of the harness in a reply stops the study. Tasks come from a separate AI session that sees only a format page and writes its own evaluator, scan and check. Only digests and counts are shown before the end.

## Order

1. The owner says yes to building and running.
2. Format page, harness, B-scan, baselines, scorer, tests. Trial with at most 12 conversations on practice networks. **Only** wording and sizes may change afterwards, once, dated here, before step 3.
3. The separate session makes the 72 tasks. Both checks pass, and both scans agree on every group. Digests, arms and code are committed.
4. One run. A technical failure is repeated at most twice; all attempts are kept. After three, the task is "failed", and criteria that need it are "not decided".
5. Raw replies are committed, then scored, then judged again with the author's evaluator. The scorer refuses a study with a missing case.

## Checked before registering

Whether such tasks can be made at all, on 18 practice networks of WSP-2 and without a model: faults of one or two numbers, then a complete scan (in floating point; the study's scan has to be exact).

| Fault | Repair by one number of the same layer | of the other layer |
|---|---|---|
| one number in layer 1 | 140 of 140 | 3 of 140 |
| one number in layer 2 | 89 of 89 | 4 of 89 |
| two numbers in layer 1 | 72 of 144 | 0 of 144 |
| two numbers in layer 2 | 49 of 72 | 6 of 72 |

So both possible and impossible tasks are easy to make. Not checked yet: the faults for three numbers.

## Open before step 2

- **The model.** *Proposed: `claude-opus-5-6` with effort high, as in WSP-1 and WSP-2.*
- **The author of the tasks** would again be of the same model family. *Proposed: go on, and say so.*

## Amendment of 2026-12-26

Written after the trial on practice networks and **before the hidden tasks exist**. The two open points are decided as proposed: `claude-opus-5-6` with effort high, and a separate session of the same model family as author. **No criterion, arm, limit or prompt changes.**

**The trial** (12 conversations, all used; practice tasks made by this repository's own generator):

| Arm | Result |
|---|---|
| M-read | 8 of 8 right: 3 repairable, 2 healthy, 3 impossible, with 2,800 to 5,600 tokens each |
| M-part | 1 of 2 right: a healthy network called healthy (confidence 56), a repairable one repaired wrongly (66) |
| M-tested | 2 of 2 right |

So the expectation "D4 not met" may be too low. **It stays as written.** The practice networks are tidy, with many round numbers and zeros, and may be easier than the hidden ones. If M-read is right nearly everywhere, D5 cannot be met, because nothing is left to improve.

**Made precise, without changing a criterion:**

- *A change* counts as the answer "change" also if the executor refuses it, or if it changes nothing. For D3 it counts in both cases. Two answers at once, or a change with empty lists, are unreadable.
- *M-tested* is told that something is wrong, so "nothing is wrong" is not offered to it.
- *B-scan* works with whole numbers and fractions: for one place, the right values form spans, computed exactly for all real numbers. For three numbers the search tries all pairs and all threes within a row, then others by chance, 30 seconds a task. On two practice studies it was
  right on 71 and 70 of 72, and on everything that has to be proven.
- *B-odd:* distance from the median of the tensor, divided by the median distance; the best value comes from the complete scan of that place.
- *Random changes:* places in the allowed layer, new numbers drawn from the numbers of the same tensor.
- *The author's evaluator* offers functions with fixed names, among them a complete scan. The two scans are compared place by place.

## The hidden tasks, before the run

Dated 2026-12-26. Only counts, digests and the author's general notes were looked at. **Nothing in the study changes.**

- The author's check passes (47 rules, 7,075 checks), and so does ours. The two exact scans, written without sight of each other, agree on every place of all 72 tasks.
- **B-scan is right on 71 of 72**, and proves all 64 tasks that it has to prove. It misses one repair with three numbers in 25 seconds. So the first paragraph of the results has to say that ordinary code is better, unless M-read is right on all 72.
- B-odd repairs 2 of 24. Random changes repair 0.25% on average.
- **Four ways**, each 6 times in every group; three kinds of oddities, each 4 times.
- **Known weaknesses, in the words of the author's notes:** the tasks were chosen among up to nine candidates each so that surface features separate the groups as little as possible. The faulty number is never extreme and never the only one of its sign. A fault in layer 1 can put one unit
  out of line with the others. The kinds of faults are not equally frequent in R and I.
