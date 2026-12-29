# NCC pilot, new design: compiling in small steps

Date: 2026-12-29. Status: **run on 2026-12-29, failed in practice** ([`STEPS_RESULTS.md`](STEPS_RESULTS.md)). Below this line nothing was changed since the registration. The owner approved at most **1.5 million output tokens** of the Claude model.
The first design failed on its compiler in two attempts ([`PILOT_RESULTS.md`](PILOT_RESULTS.md)): 25 replies of 32,000 or 64,000 tokens, all thinking, no line of a program. Everything is invented. It says nothing about real customers (A19).

**The question is the pilot's, still open:** do these messages need a model? Before it comes a smaller one: **can this compiler produce a program at all, if it never has to do more than one thing at a time?**

## 1. What is taken over

The four businesses, their 160 messages, 32 examples and right answers, unchanged (section 9). They may be used: no compiler saw more than the examples, and no arm has answered a message. P1 (the messages are clear) held and is not measured again.
Also unchanged: what a right answer is, the 1.5B and the 4B, the room in which programs run, and the rule that nobody who writes sees this repository.

[`PILOT_REGISTRATION.md`](PILOT_REGISTRATION.md) holds wherever this page says nothing else. After this run the four businesses are spent, whatever comes out.

## 2. The new compiler

Every step is a new conversation without tools. It gets only what it needs, and its result is checked before the next one starts.

| Step | Sees | Gives | Checked by |
|---|---|---|---|
| **1 fields** | rules, tables, commands, 8 examples with right answers | its own list of 4 to 9 fields, and their values for the 8 examples | the format |
| **2 rules** | rules, tables, commands, its fields. No message | a program `fields → answer` | it runs on its own values of the examples and must give the right answers |
| 2b correction | what was wrong on the examples | better fields, values or program. Only if something was wrong | the same |
| **3 plan** | tables, fields, examples with values. **Not the rules** | at most 4 parts. Each part names its fields, and says whether the 1.5B is asked or code does it alone | every field exactly once |
| **4 parts**, one conversation each | tables, fields, examples with values, the plan | a function that reads the fields of this part. A part with the model may ask it once | it runs on the examples and is compared with the values of step 1 |
| 4b correction | what this part got wrong on the examples, or that its reply was too long | the part again | the same |

- **Steps 1 and 2 are made once and serve both arms.** So `compiled` and `compiled-without-model` differ only in the reading, which is what the question is about. For the arm without a model, steps 3 and 4 never mention one.
- **The author's list of fields is not shown to the compiler.** Finding the fields is part of compiling.
- **Putting it together is our code**, the same for every business: parts in the order of the plan, a later one sees the fields of the earlier ones, then the rules program. A part that ends in an error, or a value that its field cannot have, counts as "not said".
- **At most 2 corrections of parts for each arm and business:** first parts that are missing, then those with the most wrong values, equal ones in the order of the plan. The last version that runs counts.
- **Every prompt says how much room there is** and that a longer reply is lost.
- A reply that breaks the format is asked for once more in steps 1 and 3. In steps 2 and 4 the correction serves for that too.
- **The prompts are the same for all businesses** and contain nothing from any of them. A test checks that.

**Why this may work.** The same model wrote programs from given fields to answers for these businesses in 4,700 to 5,900 tokens, and read 48 messages into given fields in 4,000 to 4,800. Nobody has measured steps 1, 3 and 4. Step 4 is the risk: that the first design got lost
in the reading is a guess. Splitting a task into typed steps is not new ([PlanCompiler, 2604.13092](https://arxiv.org/abs/2604.13092)); no new search was made for this page.

## 3. Practice, with a stop

**On the tool hire only, steps 1 to 4 for both arms. None of its 40 messages is played.** What may be looked at: whether a reply was cut, whether it has the format, how long it was. What the parts got right on the examples is not used to change a prompt.

| Round | Setting | What follows |
|---|---|---|
| 1 | effort `high`, as in the first design | both programs complete: **they count as the result for the tool hire**, and this setting holds for all |
| 2, only if round 1 left a part missing after its corrections | steps 3 and 4 again with effort `medium` | the same; steps 1 and 2 stay |
| | still incomplete, or step 1 or 2 gives nothing in round 1 | **the run ends, and the line with it** (section 6) |

Mistakes of the harness that show up in practice may be repaired, and each is listed in the freeze page. Prompts, limits and rules are frozen after practice, before the other three businesses are compiled.

## 4. Arms

| Arm | |
|---|---|
| `compiled` | steps 1 to 4, the 1.5B may be asked, at most 4 times for a message |
| `compiled-without-model` | the same fields and rules program, all parts are code |
| **`strong-reader`** (new) | the compiler's model reads the 40 messages into the compiler's fields, then the same rules program. It separates mistakes in reading from mistakes in fields and rules |
| `reference` | the author's fields, the first programmer's program, the 1.5B as reader. As before, no Claude tokens |
| `direct` | the compiler's model answers itself, ten messages at a time, as before |
| `free` | the 4B on ten messages of each business, **only if S1 to S3, P2, P3 and P4 hold**, to measure time for a study |

## 5. What must hold

| | Criterion |
|---|---|
| **S1** it compiles | in at least 3 of the 4 businesses both programs are complete: fields, rules program, and every part |
| **S2** the frame is right | `strong-reader` is right on at least 90% |
| **S3** small enough | at most 10% of all calls in steps 1 to 4 were cut at their limit, corrections included |
| **P2** needs a model | `compiled-without-model` is right on at most 75%, **and** `compiled` is right on at least 10 points more |
| **P3** solvable | `direct` is right on at least 90% |
| **P4** it runs | in `compiled`, at least 95% of the messages pass without an error in a part or in the rules program |

- **P2 and P4 are counted over the businesses in which both programs are complete.** With fewer than three they are "not measured", never zero. A missing program without a model would make the model look needed; that must not happen.
- S2 and P3 are counted over all four businesses; one whose fields or rules program is missing makes S2 "not measured".
- P2, P3 and P4 keep the numbers of the first registration. P4 had to be worded anew, because an error in one part no longer stops the program.

**Always reported, without a criterion:** each arm by business, language and kind of answer; wrong commands that would have been carried out; how often an arm acts on `not_decided`; right values for each part against `strong-reader`; what each plan gave to the model and what to code;
tokens and computing time for each step, failed and cut calls included; the same numbers without the tool hire, on which was practised.

## 6. What follows

The first row that fits counts.

| Result | Consequence |
|---|---|
| Practice fails, or S1 missed | **the line ends.** "This model could not compile these tasks, neither in one piece nor in steps, within these limits." No third design |
| **`compiled-without-model` is within 5 points of `compiled` or better** | **no study in this form.** `reference` and `strong-reader` say why: a good `reference` means that the language is too easy, a bad one that the 1.5B reads too poorly |
| S2 missed | fields or rules are the weak point. P2 is reported but decides nothing. A repair needs a new registration and new businesses |
| P2 missed otherwise | "not shown"; no study |
| P3 missed | the messages are too hard, or the right answers are doubtful; no study before that is clear |
| S3 or P4 missed | the interface or the limits have to change first; a new pilot with new businesses |
| All hold | a study with new businesses is **proposed**, with a cost worked out from the measured one. The owner decides |

Nothing here compares `compiled` with `free`, and nothing here is a gain in quality. That would be the study's question.

## 7. Tokens: the sum, made beforehand

Limits for one reply, thinking included. Every row is the worst case: each call cut at its limit, each repetition and correction used.

| | Limit | Most calls for a business | Most tokens for a business | For four |
|---|---:|---:|---:|---:|
| 1 fields | 16,000 | 2 | 32,000 | 128,000 |
| 2 rules | 16,000 | 1 | 16,000 | 64,000 |
| 2b correction | 16,000 | 1 | 16,000 | 64,000 |
| 3 plan, two arms | 6,000 | 4 | 24,000 | 96,000 |
| 4 parts, two arms | 12,000 | 8 | 96,000 | 384,000 |
| 4b corrections, two arms | 12,000 | 4 | 48,000 | 192,000 |
| `strong-reader` | 20,000 | 1 | 20,000 | 80,000 |
| `direct` | 16,000 | 4 | 64,000 | 256,000 |
| Practice, round 2 | as steps 3 and 4 | 16 | | 168,000 |
| **All** | | | | **1,432,000** |

- **The whole worst case fits below 1.5 million.** The rest, 68,000, is for calls that fail technically: they are charged in full and repeated at most twice.
- A call starts only if its limit still fits beside what is used and what is running. If something does not fit any more, it is missing and reported as such.
- **Practice alone costs at most 400,000**, calls that fail technically apart. If it fails, nothing more is spent.
- What it will really cost is not known; the measured steps suggest clearly less.
- The compiler is told in step 4 that it has room for about 12,000 tokens. That limits the arm without a model too, which may want long lists of words. "Needs a model" therefore means: with this room and these 8 examples.

## 8. Order of the run

1. Build and test without any model. 2. Practice on the tool hire. 3. Freeze page with digests of prompts, code and businesses. 4. Compile the other three; commit the programs. 5. Play `compiled`, `compiled-without-model` and `reference`; ask `strong-reader` and `direct`.
6. **Commit all answers before anything is counted.** 7. Count, and count again with a second program that shares no code with the first. 8. Results, whatever they are.

One run. No prompt, message, rule or program is changed after the freeze.

## 9. Files that must stay as they are

First 16 digits of the SHA-256, under [`benchmarks/capability_compilation/pilot/`](../../benchmarks/capability_compilation/pilot/):

| | `business.json` | `right.json` |
|---|---|---|
| tools | `f5992cabfb7ef330` | `ba4788e672ea9b3c` |
| pool | `ea47da0060f51e25` | `4310c0c4ba614fc1` |
| bikes | `b66dc9bff42f29c8` | `4ada557ba12962a1` |
| gardens | `07eff0e79f60617f` | `776a1cd3726f4b63` |

The new run gets a folder of its own, `benchmarks/capability_compilation/steps/`.

## 10. Limits

- **Four businesses are four cases.** They were written by the same model that compiles, reads and answers. What it always misunderstands in the same way is not noticed.
- **Whoever writes the prompts has seen the rules, fields and examples of the tool hire**, and the results of the first design. The numbers without the tool hire are therefore given too.
- One model as compiler, one as small reader, one run.
- The program is stitched together by our code in a fixed way. A result holds for this way of compiling, not for compiling as such.
- The configuration of record, the 0.90 bar, no fine-tuning, A19 and all promotion gates stay as they are. Nothing here promotes anything.
