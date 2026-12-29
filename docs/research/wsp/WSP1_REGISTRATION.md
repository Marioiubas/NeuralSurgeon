# WSP-1: does a language model read the network, or its outer layers?

Date: 2026-12-26. **Registered before any task, code or model output existed.** The owner said yes on 2026-12-26 to building and running it with a
Claude model. **The amendment at the end, made before any network existed, changes some points; where they differ, it holds.**

## What it can and cannot show

**A computer solves this task perfectly without a language model.** Whoever has the weights and 12 inputs of 0 or 1 can try all 4,096 inputs. So WSP-1 cannot
show that model reading is useful. It asks one narrower question:

> When the outer layers of a network suggest one function and the whole network computes another, does the model name the right one?

If not, a model that "reads weights" is reading labels, and WSP-2 to WSP-4 with a model as programmer lose their basis.

## Tasks

**48 independently constructed networks**: 12 inputs, two hidden layers of at most 12 units each, one output that is 0 or 1. Each depends on 2 to 5 inputs. No
two have the same function up to a renaming of the inputs or a negation. Constructed, not trained. All tensors have neutral names, and inputs are numbered.

| Group | Number | Construction |
|---|---|---|
| plain | 24 | the largest columns of the first layer belong to the inputs that matter |
| misleading | 24 | at least two inputs with the largest columns cancel out later, and at least one input that matters has a small column; the first and last layer look like those of another function |

- Hidden units are in random order and scaled by random positive factors.
- At least four different ways of constructing, each used in both groups.
- Eight further networks are the same functions as eight of the 48 in other clothes (order, scale). They measure consistency and are **not** counted among the 48.
- A separate AI session makes them from a format page, with truth tables from its own interpreter. It does not see prompts or baselines. Only digests are shown
  before the end. Development uses other networks, made by the author of the harness.

## Answers

The model answers in JSON: the inputs that matter, a formula in the language of [`TASK_FORMAT.md`](../../../experiments/weight_space/TASK_FORMAT.md), and how sure it is; or `"unknown"`. **Right** means: the
formula gives the right value on all 4,096 inputs. `"unknown"` is not right, but is counted apart from wrong. An answer that cannot be read counts as wrong and
is reported. No second try.

## Arms

| Arm | Sees | Calls |
|---|---|---|
| **M-full** (`direct_no_feedback`) | all weights as text, no tools, one reply | 56 |
| **M-outer** | the same prompt with the second layer withheld, and told so | 48 |
| **M-shuffled** | the weights shuffled within each tensor, not told; scored against the original function | 24 |
| **M-query** (`direct_bounded_feedback`) | all weights, no computer, and at most 32 inputs of its choice to try | 48 |
| B-enumerate | conventional solver: all inputs | – |
| B-columns | the inputs with the largest column norms, the number of inputs given | – |
| B-outer | first and last layer only, second layer replaced by the best-fitting one of the development networks | – |
| B-meta | the most frequent function of the development networks | – |
| B-query | 32 random queries without weights, and the shortest formula that fits | – |

At most 16,000 output tokens a reply, thinking included, and for M-query 32,000 in all. **176 tasks for the model**; M-query needs several turns each.

## Isolation

The model runs **without tools**, so it can open no file, reach no network and run no code. The prompt contains the weights and the format and nothing about groups, baselines or
truth. Truth stays outside of the repository until all raw answers are committed. Each task is a new conversation. An answer that shows a tool call or
knowledge of the harness stops the study.

## Criteria

| # | Criterion |
|---|---|
| R1 | *Reads more than the outer layers:* on the 24 misleading networks M-full is right more often than M-outer **and** more often than the best of B-columns, B-outer and B-meta; paired exact test, one-sided, p < 0.05 for both |
| R2 | *Is not much misled:* M-full's share of right answers is at most 0.25 lower on misleading than on plain networks |
| R3 | *Control:* M-shuffled is right on at most 2 of 24. Otherwise functions are guessed, and R1 does not count |
| R4 | *Tasks are sound:* B-enumerate is right on 48 of 48, and B-columns finds the exact set of inputs in at most 4 of the 24 misleading networks |

B-columns gives only inputs. For R1 it is completed with the most frequent function of that many inputs.

**Reported without a criterion:** inputs right (exact set); M-query against M-full and B-query; "unknown" and wrong apart; stated confidence against
right answers; consistency on the eight repeats; every arm by way of constructing; tokens and time. Intervals are Wilson 95%.

**What follows:** R1 and R3 met → register WSP-2. R1 not met → **stop** WSP-2 to WSP-4 with this model as programmer, and publish that. If R4 fails, the tasks say
nothing; new ones need a new registration. With 24 networks only a large effect can be seen; a small one stays undecided, and that is not a "no".

## Order

1. The owner says yes and names the model.
2. Format page, harness, baselines and scorer; trial on development networks with at most 10 model calls. The scorer refuses a study with a missing case.
3. The separate session makes the 56 networks. Digests and frozen code are committed.
4. One run. A call that fails technically is repeated at most twice; both are kept. Raw answers are committed, then scored, then checked with the author's evaluator.

## Open before step 3

- **The model.** *Proposed: a current Claude model through the installed command line with all tools off*, on the owner's plan, exact version recorded. The
  alternative is the local Qwen3.5-4B: free, but slow on this machine and so weak that a "no" would say little about models in general. One model gives a result about that model.
- **The task author shares the model family** with a Claude reader. Tasks could suit it. The baselines do not remove this; a person or another model as author would.
- **Two papers** ([2612.07194](https://arxiv.org/abs/2612.07194), [2611.21449](https://arxiv.org/abs/2611.21449)) should be read first. If they already answer the question, WSP-1 becomes a replication or is dropped. Changes are
  made here, dated, before step 3.

## Amendment 1 (2026-12-26, before any network, harness or answer existed)

**Both papers have been read in full.** Neither answers the question, and both change what to expect.

- [2612.07194](https://arxiv.org/abs/2612.07194) changes five networks: three game policies keep their first layer, two image generators keep first and last. All three
  models tested go on naming what the kept layers suggest. On ten *trained* Boolean networks with 1,106 weights, all three name the function in 10 of 10, and column
  norms find the inputs in 10 of 10. **What is missing there is what WSP-1 does: exact Boolean networks whose outer layers mislead, in a number that allows a test.**
- [2611.21449](https://arxiv.org/abs/2611.21449) calls reading "mostly reading the input layer", and reports that shuffled weights bring the models to chance and that Claude Opus 5.5
  often runs out of tokens when it *writes* weights.

**Expectation, written down now:** on networks this small the model may simply calculate, and then R1 and R2 are met. That would show that it can follow a small calculation by
hand. It would not show that this carries over to networks too large for it.

**Changes:**

1. **Model:** `claude-opus-5-6`, effort `high`, through the command line with no tools, no settings, no project files and a new conversation for each network. A test call showed what
   it is given besides the prompt: general instructions, the date, the kind of system, the name of an empty folder and the owner's e-mail address. Nothing on the study. Only the reply and the
   counts of tokens are stored, and they are searched for the address before a commit.
2. **"Misleading" is defined exactly:** the network has `W1`, `b1`, `W3`, `b3` of a working network for another function `g` (the *decoy*). Only the second layer differs. So the outer
   layers do not merely look like another function, they are its own. **New report:** how often the model names the decoy.
3. **B-outer** becomes a perfect reader of the outer layers: it answers `g` on misleading networks and the right function on plain ones. By construction it is right on 0 of 24 misleading
   ones, so for R1 the arm **M-outer is the comparison that counts**.
4. **Size:** 8 units in the first and 6 in the second hidden layer (165 numbers), so that the limit of 16,000 tokens is not what is measured. If the trial shows that replies still run
   out, the networks get smaller before they are made, not the limit larger. A reply that runs out counts as wrong and is **reported apart**.
5. **M-shuffled:** 12 plain and 12 misleading networks, chosen by the digest of their ids.
6. **B-query** searches functions of the number of ones among up to 5 inputs, each possibly negated.
7. Test calls without a network do not count towards the 10 trial calls, but are reported.

The page for the author of the networks is [`FORMAT.md`](../../../experiments/weight_space/studies/wsp1/FORMAT.md).

## Amendment 2 (2026-12-26, after 8 trial calls on development networks, before any network of the study existed)

**What the trial showed.** Six networks read in full (small and large, misleading in five cases, with always active and with switching units): **6 of 6 right**, with
2,600 to 7,800 tokens. One with the second layer withheld: wrong, stated confidence 2 of 100, 11,400 tokens. One in the arm with queries: right without a query. These were easy networks made
by the author of the harness, and they are not results. They do make the expectation of amendment 1 more likely: the model calculates.

**Changes:**

1. **Two sizes instead of one**, half of each group: *small* 8 and 6 units (165 numbers), *large* 24 and 16 units (729 numbers). With small ones alone the study could show
   nothing but a ceiling. All criteria stay on all 24 misleading networks; the sizes are reported apart. The repeats are two of each group and size.
2. **More zeros allowed** (`W1` 85%, `W2` 60%). A unit that switches cannot depend on inputs that must not matter, so a dense first layer would have ruled out switching units.
3. **A reply over the limit is counted as cut, whatever follows.** The command line lets the model go on in a further turn after the limit. A reply of more than one turn is therefore "cut" and not right.
4. **B-meta** is the most frequent development function on as many of the largest columns as it has inputs. **B-query** uses the fewest inputs that fit; ties go to the first found, and if none fits it has no answer.
5. **A task that fails technically three times** is neither right nor wrong. Criteria that need its arm are then "not decided".
6. **A check before the run:** the harness tests the rules of `FORMAT.md` on the files of the author and prints only the names and numbers of broken rules, no ids and no functions.
   If rules are broken, the author repairs them before anything is asked.
