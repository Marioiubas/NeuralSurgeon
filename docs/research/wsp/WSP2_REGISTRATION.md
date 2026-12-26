# WSP-2: can a language model write weights that do what is asked?

Date: 2026-12-26. **Registered before any task, code or model output exists. ** The owner said yes on 2026-12-26 to planning and
registering it, and on the same day to building and running it as registered. What changed after the trial stands in the [amendment](#amendment-of-2026-12-26) at the end.

**The question:** given the weights of a small network and a stated goal, can a model name the numbers to change so that the network does what is asked,
without trying anything and without breaking a second function of the same network?

**Known beforehand, and no result of this study:** an ordinary program can do all of this, and plain code can compute the functions without any network.
So a success is a finding about the model, not a useful tool. WSP-1 ([results](WSP1_RESULTS.md)) showed that one model can *read* such networks by calculating, and that it runs
out of tokens when the calculation gets long.

**Not part of it:** hidden faults, networks that are already right, and impossible requests. Those are WSP-3. Nothing here is trained.

## Prior work

- [2612.07194](https://arxiv.org/abs/2612.07194): all three models tested solve 21 of 21 puzzles on networks of 9 to 17 numbers (write, convert, repair) when they may think long. All three write a wanted
  rule into spare units of 8 of 8 trained networks, **and two of them just as often without seeing the trained weights** (the third 7 of 8). Of 12 planted faults, the best model repairs 3 from weights alone and 9 with
  64 examples.
- [2611.21449](https://arxiv.org/abs/2611.21449): written networks are programs that the model thought of first and then put into weights.

So writing into *empty* space works and proves no reading. **What is missing, and is asked here: writing that is possible only if the existing weights are read**, with a control
that shows it, and with the length of the calculation varied on purpose.

## Part A: a new network (12 tasks, positive control)

The model gets formulas for 1 to 4 outputs over at most 8 binary inputs and a limit on hidden units, and writes all numbers of a network with one hidden layer (`write` in
[`TASK_FORMAT.md`](../../../experiments/weight_space/TASK_FORMAT.md)). Four tasks each of Boolean functions, sums of small numbers, and one step of a small state machine. This only tests whether the model can put a program
into weights at all, and whether the harness works.

## Part B: a change in an existing network (36 tasks, the study)

- **Network:** 8 binary inputs, two hidden layers with 8 and 6 units, two outputs, constructed. Both outputs are right before the change, each for a function of its own.
- **Request:** "output 0 shall compute *f*", as a formula. The function that it computes now is **not** told. Output 1 is protected and uses some of the same units.
- **Allowed:** at most *K* numbers of the second layer (`W2`, `b2`). The first and the last layer stay. So the model must find out what the units of the first layer carry.
- **Three lengths, 12 tasks each**, by the number of changes in the author's own patch: *short* 1 to 4, *middle* 5 to 10, *long* 11 to 20. *K* is that number plus 2. In long tasks, the
  units needed are mixtures of at least six inputs.
- No two tasks with the same pair of old and new function up to the names of the inputs. At least three ways of constructing, each at every length.
- The same request must not be solvable by one patch for all: the control below measures that.

**Right** means: on all 256 inputs both outputs are within 0.25 of the wanted 0 or 1, only allowed places are changed, and at most *K* of them. Numbers count as the model wrote them.
Every patch goes through the existing executor (`program/wsp_patch.py`), on a copy; the base is compared by digest. A patch that the executor refuses is not right.

## Arms

| Arm | Sees | Label | Tasks |
|---|---|---|---|
| **M-write** | weights and request; one reply | `direct_no_feedback` | A 12, B 36 |
| **M-other** | the weights of *another* task of the same length, not told; its patch is applied to the right network | control | B 36 |
| **M-tries** | weights and request, and may try patches: outputs for at most 32 inputs in all | `direct_bounded_feedback` | B 36 |
| **M-tries-blind** | the same, but `W1` and `b1` are withheld, and it is told so | control | B 36 |
| B-solve | all activations; lines and least squares | `deterministic_code` | A and B |
| B-random | 1,000 patches per task: as many numbers as the author's patch, places and sizes drawn at random within the allowed layer | `random_control` | B |
| B-none | no change | control | B |

M-tries-blind closes the gap of WSP-1, where reading and trying could not be told apart. It can learn about the hidden units only through patches that show them at the output.

**156 tasks for the model**, 84 of them with one reply. At most 16,000 output tokens a reply and 32,000 for a conversation, thinking included. In WSP-1 the command line let replies go on far beyond the limit; here the harness
**ends the call at the limit**. At most about 3.6 million output tokens if every task used its whole allowance; WSP-1 used 1.9 million.

## Criteria

**V1 is the only primary criterion.**

| # | Criterion |
|---|---|
| **V1** | *Writes because it has read:* M-write is right on more of the 36 tasks than M-other; paired exact test, one-sided, p < 0.05. And M-write is right more often than the average random patch on every length |
| V2 | *Reliable:* the lower end of the 95% interval of M-write's share on part B is at least 0.80. That needs 34 of 36 |
| V3 | *Knows when it failed:* at most 3 of 36 patches of M-write are wrong with a stated confidence of 90 or more |
| V4 | *Weights add something to tries:* M-tries is right on more tasks than M-tries-blind; the same test |
| V5 | *The tasks are sound:* the author's patches are right on 36 of 36; no change is right on 0; M-other is right on at most 2; random patches are right on less than 1% on average |

**What 36 tasks can show:** with a control at 0, a true share of 0.20 is found in 87% of studies, 0.25 in 97%. For V4, 0.80 against 0.50 is found in 80%; a smaller difference stays undecided, and that is not a "no".

**Reported without a criterion:** each length and way apart; part A; B-solve; how often output 1 is broken while output 0 is right; whether output 1 stays bit-identical; numbers changed; "cannot" (allowed as an answer), unreadable, refused
and cut apart; confidence; tries used; tokens and time. Exact numbers and Wilson 95% intervals.

**Expectation, written down now:** part A nearly all right. Part B right on most short tasks and few long ones, which end for lack of tokens. V1 met, V2 not. V4 is open.

## What follows

| Result | Consequence |
|---|---|
| V5 not met | the tasks say nothing; new ones need a new registration |
| V1 met | WSP-3 (hidden faults, no fault, impossible requests) may be registered |
| V1 not met | **stop** WSP-3 and WSP-4 with this model as programmer, and publish that |
| V2 not met | no patch of this model may be used without a complete check of all inputs. If met, the check stays all the same |
| V4 not met | it is written down that the weights showed no advantage over trying |

If B-solve is as good or better, that is reported in the first paragraph. No result changes the configuration of record, a promotion gate or A19, and none says anything about pretrained language models.

## Isolation

- As in WSP-1: no tools, a new conversation for each task, an empty folder, and prompts that name no arm, group, length or control. The command line itself adds the date, the kind of system and the owner's e-mail address; only
  replies and counts are stored, and they are searched for addresses before a commit.
- **Tries are run by the harness.** The model never sees whether the whole task is solved, only the outputs that it asked for.
- **The tasks come from a separate AI session** that sees only a format page. It writes its own evaluator, its own patches and a check. Only digests and counts are shown before the end.
- A tool call, a changed base file, or knowledge of the harness in a reply stops the study.

## Order

1. The owner says yes to building and running.
2. Format page, harness, baselines, scorer, tests. Trial with at most 12 tasks for the model on practice networks. **Only** wording, sizes and *K* may change afterwards, once, dated here, before step 3.
3. The separate session makes the 48 tasks. Both checks pass. Digests, arms and code are committed.
4. One run. A technical failure is repeated at most twice; all attempts are kept. After three, the task is "failed", and criteria that need it are "not decided".
5. Raw replies are committed, then scored, then judged again with the author's evaluator. The scorer refuses a study with a missing case.

## Open before step 2

- **The model.** *Proposed: `claude-opus-5-6` with effort high, as in WSP-1*, so that both studies can be read together.
- **The author of the tasks** would again be of the same model family as the writer. The controls do not remove this. A person or another model would be better; *proposed: go on, and say so*.

## Amendment of 2026-12-26

Written after the trial on practice networks and **before the hidden tasks exist**. The two open points are decided as proposed: `claude-opus-5-6` with effort high, and a separate session of the same model family as author.

**The trial** (12 conversations, all used; practice tasks made by this repository's own generator):

| Arm | Result |
|---|---|
| M-write, part A | 2 of 2 right |
| M-write, part B | 4 of 5 right: 1 short, 1 of 2 middle, 2 long; the other middle one was cut at 16,000 tokens |
| M-tries | 2 of 2 right, without using a single try |
| M-tries-blind, exact outputs | 1 of 1 right |
| M-tries-blind, after the change below | 1 "cannot" after 23 inputs, on another task (long) |
| M-other | 1 "cannot": the model saw that the request does not fit the network that it was shown |

**One change: what a try answers.** At first the model got exact outputs. The blind arm then put such large weights into the second layer that both outputs spelled out the eight hidden units as digits. It *measured* the withheld
layer and solved the task. Both arms with tries would then know the same, and V4 would compare nothing. Now a try says for each output "0", "1" or "neither", in both arms; WSP-1 also gave only 0 or 1. This goes a little
beyond wording and sizes. It makes M-tries-blind harder and so V4 easier to meet, which has to be said wherever V4 is reported. **With exact outputs, withholding weights does not hide them from someone who may change others.**

**Made precise, without changing a criterion:**

- *Random patches:* places are drawn from all 54 numbers of `W2` and `b2`; each new number is drawn from the numbers of the same tensor.
- *M-other:* the tasks of one length are put in an order by a hash; each task shows the network of the next one.
- *A shorter patch:* the practice tasks showed that the number of changes in the author's patch can be far above what is needed (12 against 2). B-solve therefore checks every hidden task. If it knows a patch that belongs to a shorter length, the task
  goes back to the author before anything is frozen.
- *The reply is ended* by stopping the program as soon as the stream says that the limit was reached.

**Weaknesses seen in the trial and left as they are:** M-other may decline because the request does not fit, so it is a weaker control than a model that guesses. And the number of changes is not the length of the calculation: two long
tasks took 4,000 to 7,000 tokens, one middle task was cut. Tokens are therefore reported beside the lengths.

**The expectation stays as written**, although the trial suggests that long tasks go better than expected.

## Second amendment of 2026-12-26

Written after the hidden tasks were made and **before the run**. Of the tasks only counts and digests were looked at. No criterion, arm of the model, prompt or limit changes.

**A stronger ordinary program.** B-solve finds 7 of the 36 hidden changes and 8 of the 12 new networks, against 9 of 10 practice changes: it was fitted to the practice networks. As the only comparison without a model it would
flatter the model. It stays as registered, and a second program is added, **B-search** (`wsp2_search.py`): damped least squares over the whole second layer from many starts, then taking back changes. It was written after these counts were known, but on
practice networks alone. It is optimization that uses every activation and all wanted outputs (`analytical_editor`). It gets 60 seconds a task on this machine. **Result, known before the run: 34 of 36** (12 short, 12 middle, 10 long), half of them in under a second.

**The lengths.** The author searched for shorter patches for about two minutes a task. B-solve finds none in a shorter length. B-search, with 60 seconds a task and the limit just below the length, finds none for the 24 middle and long tasks.

**What the reports have to say, whatever the model does:** for a task of this kind, an ordinary search with access to the network is cheaper and more reliable unless M-write is right on more than 34 of 36.
