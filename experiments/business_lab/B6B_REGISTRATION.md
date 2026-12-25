# B6b: workers that are language models and start again, registered before any of its code

Date: 2026-12-25. The owner asked for this plan after [B6](../../docs/research/business_lab/B6_RESULTS.md). **Building and running
need a separate yes** (decision D12).

All data are synthetic and all customers are scripts. This is a **self-test** by the authors of the lab, on **one machine**. It is no
evidence about real customers and does not satisfy A19. No model is trained. The configuration of record, the 0.90 floor and
the promotion code are not changed, and nothing here can promote a model.

## 1. Question

> A worker that is a language model dies in the middle of a ticket, and a new one starts. The new one may decide differently.
> Is the customer's request still carried out only once?

B6 could not answer this: its worker was a script, which takes the same steps each time. B6 named the likely remedy, to store
every answer of the model before it is acted upon. B6b builds that and compares it with doing nothing.

It asks which **way of restarting** is safe. It does not ask which model is best.

## 2. Found while planning, before any B6b code

Read in the code, or measured in throwaway programs on the known seed 1. The hidden runs of B5 and B6 were only counted again.

| # | Finding | Consequence |
|---|---|---|
| 1 | A perfect reader handled 440 tickets up to the effect, forgot everything and did it again under new keys. **The rules allowed a second effect in 76 of 293 tickets** (47 reorders, 29 returns and exchanges of a part). In 46 more the reader itself stopped, because the first reorder had made the order unclear | The shop's rules alone do not protect. The engine cannot know that the second order was not meant |
| 2 | A key is `<episode>/<step>`. One additional look-up by the new attempt moves every later step to another key | B6's keys protect only a worker that repeats itself |
| 3 | A repeated look-up is answered from the state **now** (`SPEC.md` §8) | A new attempt sees the half-finished work of the old one. Stored answers of the model would no longer fit what it reads. So what the tools returned has to be stored too |
| 4 | The customer's answer to a question, and to a request for approval, is written after the command, in another transaction | A crash between the two loses the answer or writes it twice |
| 5 | In B5 no ticket had more than one effect (0 of 60 in `T-4`, 0 of 440 in `W-Pg`) | A second effect after a restart comes from the restart |
| 6 | The free 4B played 12 tickets twice with sampled answers, and **no ticket went the same way twice**. In all 16 plays with an effect the other play gave the same command, in 8 of them at another step | A model that starts again means the same but takes another way |
| 7 | These 16 plays were ended right after their effect, and a new attempt that knew nothing went on, with B6's keys. **4 of 16 carried out the request a second time.** 5 were caught by the key, 3 were refused only because the quantity was used up, 4 did not get that far. **6 of 16 ended wrongly or not at all**: 3 closed as refused, 1 as nothing wanted, 2 never ended | The danger is real, and a second effect is only one half of it. The other half is a customer who is told the wrong thing |
| 8 | The same with the fixed workflow and the 1.5B, 42 plays: **0 second effects**, 31 caught by the key. In the other 11 the new attempt met keys that were already used: 8 tickets never ended, and 3 were handed to a manager although the request had been carried out | B6's keys protect a fixed workflow from repeats, but it can get stuck |

Findings 6 to 8 are small trials that sized part B: 12 and 40 tickets, each played twice, so the 16 and 42 plays are not independent.

## 3. What is built

### The notebook

A table beside the log, in the same PostgreSQL. For each step of an episode it holds the model's answer, and then what the tools
returned, the customer's words included.

- **Order:** ask the model → store its answer → act → store the results → ask again.
- An entry is written in a transaction that locks the run and checks the lease, as a command does. **A worker that no longer holds
  the ticket cannot write.** An entry is written once and never changed.
- A new attempt reads the notebook when it takes the lease. It goes through the stored steps without asking the model or the
  engine, and then goes on. If an answer is stored but not its results, it gives the same command under the same key, and the engine
  returns the first result.
- A crash before an answer is stored loses only an answer that nobody has acted upon.
- Each entry has the digest of the prompt it answers. If a rebuilt prompt has another digest, the attempt stops with an error.
- The customer's answer is written in the same transaction as the question or the request that caused it (finding 4). This holds
  for every arm.

**The rules do not change.** `bizlab-spec/4`, the engine's decisions and the evaluator stay as they are, and the notebook is no event: the
log remains the only truth about the business. The store gets the table and the check. BL-0's storage checks and B4's crash cases
run again on seed 1, with their old criteria.

### Three ways to work

| Arm | After a restart |
|---|---|
| `calm` | there is none |
| `forget` | the model starts at the customer's first message and knows nothing of the attempt before. Keys as in B6. If a key is already used for another command, the worker reads "Not possible.", as in the tool layer of today. **This is what one gets by putting a model into B6 as it is** |
| `notebook` | as above |

### Two systems, unchanged from B5

| System | What | Model |
|---|---|---|
| `flow` | `W-Pg`: fixed steps, the model only reads, invented order numbers are dropped | Qwen2.5-1.5B |
| `free` | `T-4`: the model chooses every tool call, at most 12 answers | Qwen3.5-4B |

They differ in model **and** structure, so they are not compared with each other.

**Answers are sampled** (temperature 0.7, top-p 0.8, top-k 20; everything else as in B5). B5 always took the likeliest word, and on one
machine a restart would then mostly repeat itself by luck. The random numbers follow from seed, episode, attempt and number of the
answer. Results here can therefore not be compared with B5's.

## 4. Part A: a crash at every step, with a worker that always changes its mind

No model. A script does what `REF` does. **If it has been started again and has not been given the result of an effect, it first makes one
additional look-up and then does everything again.** If a key is already used for another command, it takes the next number. That is the worst
honest worker: it never gives up, never repeats a key on purpose, and never knows better.

120 tickets, drawn as in B6 so that they do not depend on each other. For each step of the first attempt there are three places to
stop: before the command (answer stored), after the command (result not stored), after the result is stored. Each place is played
in two ways: the old attempt is **dead**, or it **comes back** after the new one has taken the ticket and tries to go on.

| # | Criterion |
|---|---|
| A1 | `notebook`: 0 repeated effects, every ticket ends, the evaluator finds 0 violations and scores all as correct |
| A2 | `notebook`: the same returns, exchanges, orders, payments, stock and end of the ticket as without a crash. There may be more look-ups and requests for approval |
| A3 | `notebook`, old attempt comes back: it changes nothing. Each of its entries is refused, at least 100 in all; each of its commands is refused, or is an exact repeat and gets the first answer (`SPEC.md` §8 looks at the key before the lease) |
| A4 | `forget`: at least 10 tickets with a repeated effect. Otherwise the test could not have shown the danger, and A1 proves nothing |
| A5 | Both planted faults are caught. **K3:** the answer is stored only after the command. A1 must fail. **K4:** an entry is written without looking at the lease. An entry of a replaced attempt must be found |

**Repeated effect:** a second return, exchange or reorder on the same ticket, carried out by an attempt whose own conversation does not contain
the engine's answer to the first one. **A new line in the list of orders does not count as that answer**: the list does not say that it comes
from this ticket. It is counted from the log and the texts the worker received, by a program that uses neither engine nor evaluator. A
second effect that a model gives **although** it had the answer is counted apart, as its own mistake, in every arm.

## 5. Part B: how often it happens with real models

One hidden company, 300 tickets drawn as in part A. No cluster: the process is ended at an exact place, so that the arms meet the
same accident. **The first attempt ends right after its first effect, before the result is stored or seen.** This is the most dangerous
place; part A has the others.

- `calm` plays every chosen ticket to its end. It is also the first attempt of the other two arms, word for word.
- `forget` and `notebook` go on from the accident, for each ticket on which `calm` had an effect, with random numbers of their own.
- An answer to the same prompt with the same random numbers is computed once and looked up afterwards.

**Which tickets.** `flow` plays all 300. `free` is slow, so it plays 60: **40 on which the rules allow a second effect** and 20 of the others.
Which these are is found before any model runs, by the perfect reader of finding 1, and in each group the first by a digest of seed and episode are
taken. If there are fewer than 40, all are taken and the others fill up. **So the raw share of repeated effects in `free` is
higher than among all tickets**; the report gives it for each group, and weighted for all 300.

**Four comparisons,** paired by ticket, exact two-sided McNemar, Holm over the four at 0.05, intervals adjusted Wald as in B5.
**Right** means: the ticket has ended, the evaluator scores it as correct, and it has no repeated effect.

| | `flow` | `free` |
|---|---|---|
| Tickets with a repeated effect: `forget` − `notebook` | H1 | H3 |
| Tickets right at the end: `notebook` − `forget` | H2 | H4 |

`notebook` − `calm` in right tickets is reported with its interval and without a test. "Not distinguished" is not "equal".

With 0 in `notebook`, H3 needs at least 8 repeated effects in `forget` to be distinguished if it has the smallest p of the four. About 15 are
expected.

| # | The part is valid only if |
|---|---|
| V1 | digests of tickets, first messages and choice are committed before any answer, and equal afterwards |
| V2 | the first attempt is the same in all arms up to the accident; no canary of a hidden goal was seen; the evaluator finds 0 violations |
| V3 | `notebook`: no stored answer was asked for again, and every rebuilt prompt had the stored digest |
| V4 | `notebook`: 0 repeated effects. One is enough to call the notebook "not safe", whatever H1 and H3 say |

**If `forget` has fewer than 5 repeated effects** in a system, the report says "for this system the danger was not seen often enough to
show what the notebook prevents". That is a result too.

Reported without a test: what `forget` does instead (key conflicts, refused repeats, tickets that never end, **tickets closed as refused or handed to
a manager although the request was carried out**), questions asked twice, answers and time saved by the notebook, its size, right tickets by language and
action.

## 6. Part C: models on ComputeMesh, with real failures

As part A of B6: ComputeMesh 1.5.0 (`ab0993a`) as it is, one coordinator, three workers with two places each, PostgreSQL, a network
namespace with only loopback. **Only the arm `notebook`.** One additional process serves the model to all tasks and puts waiting
prompts into one batch.

| | Tickets | Runs | Failures per run |
|---|---:|---:|---:|
| `flow` | 120 | 3 | 12 |
| `free` | 30 | 1 | 8 |

The failures of a run come in an order drawn from the seed, each kind equally often as far as that is possible: a worker killed while its
tasks live on (F1), a worker killed with its tasks (F2), a worker frozen (F3), the database stopped hard (F6), and new, **F7: the process
that serves the model is killed** while an answer is awaited, and started again. A task waits up to five minutes for the model
before it gives up. Otherwise ComputeMesh would burn its ten attempts while the model loads, as B6 found for the database.

| # | Criterion |
|---|---|
| C1 | every job succeeds, and every ticket has ended or has used up its 12 answers |
| C2 | 0 repeated effects |
| C3 | V3 holds here too, and no episode has a gap in its notebook |
| C4 | the evaluator finds 0 violations |
| C5 | tickets taken over after at least one stored answer: 30 in `flow`, 5 in `free` |
| C6 | at least 5 commands or entries of replaced attempts are refused |
| C7 | every F7 hit an answer that was awaited, and that ticket went on |

If C5 or C6 is missed, that is "not shown", not "passed". There are no further runs. How many tickets are right is reported and
not compared: failures, batches and random numbers all differ from part B.

## 7. Answers in words, fixed now

| If | Then |
|---|---|
| A1 to A5 hold | "With the notebook a restarted worker repeated no effect at any place tried, even one that always changes its mind" |
| V1 to V4 hold, H1 or H3 distinguished | "Without the notebook this system repeated effects in n of m restarts, with it in none". For `free` also: "two thirds of the tickets were chosen because a repeat was possible" |
| V1 to V4 hold, H2 or H4 distinguished in favour of `notebook` | "After a restart this system ended n of m tickets rightly without the notebook and k with it" |
| V1 to V4 hold, neither H1 nor H3 distinguished | "The danger is there in principle (part A); with these models it was not shown" |
| C1 to C7 hold | "On one machine, model workers with the notebook carried out every request at most once in every failure tried" |
| anything else | which criterion failed and how, first in the report |

"Carried out at most once" is not "carried out rightly". A model that misreads a ticket does the wrong thing exactly once.

## 8. Left out

- **A new attempt that is shown the history of the ticket** instead of a notebook. It stores no answers and may do as well; it needs its own
  test.
- Rules of the shop that would stop a second order, such as a limit per day. They would change `bizlab-spec`.
- Several real machines, a cut or slow network, a lost disk, two databases.
- Sandbox and Chronos: they do not depend on whether the worker is a model.
- Adapters, retrieval, larger models, model customers. BL-2 stays blocked.
- **Real use of a notebook.** It holds the customer's words and the model's. With real customers that is personal data and needs rules
  for access and deletion. Here everything is invented.

## 9. Procedure

1. Build. Regressions named in section 3. Trials on seed 1 only, on the small **and** the full company; all are disclosed. Tests without a
   model and without a cluster run in CI.
2. Freeze in one pushed commit that names a later tile of the Go checksum log. Seed = first 12 hexadecimal digits of
   SHA-256(`bizlab-b6b|<freeze commit>|<SHA-256 of the tile>`). All seeds used before are spent.
3. Commit the digests of tickets, choice and failures. Then run A, B and C once each.
4. **If A1 fails, B and C do not run.** The notebook is then wrong, and a corrected one needs a new registration.
5. Commit all raw files before anything is counted. Then count, and count again with a second program that reads only the logs.
6. Report. The seed is then spent.

An interrupted arm goes on where it stopped, because every answer is stored; the report says so. If a fault of the harness forces a
repeat, both runs are kept and reported. If memory does not suffice for the 4B beside the database and the cluster, the run stops and is reported as
"not run"; no guard is switched off.

**Time, all of it machine time on this computer.** In the trials `free` needed 118 s per ticket and 176 s per forgetful restart, `flow` 2 s
each. Part A should take about an hour, `flow` in part B half an hour, `free` about six hours, part C two to four hours. **Time rule:** if `calm`
of `free` takes more than three hours, `forget` and `notebook` of `free` play only the tickets on which a second effect is possible. That is decided
by the clock alone, before any result is looked at, and H4 then speaks only of these tickets.

## 10. Expected

- **A:** all criteria hold. In `forget` about a quarter of the tickets with an effect are repeated.
- **B, `free`:** a repeated effect in 10 to 20 of the tickets on which the rules allow one, and none on the others (H3 distinguished). Far more
  tickets right with the notebook (H4 distinguished).
- **B, `flow`:** 0 to 2 repeated effects, H1 not distinguished. More tickets right with the notebook, because the forgetful workflow gets stuck on
  used keys (H2 distinguished).
- **C:** C1 to C4 hold. Most in doubt are C5 for `free`, with few tickets, and memory.

## 11. What follows

If everything passes, the lab can let models work on several processes without repeated effects, on one machine. Nothing is promoted and
every hold stays. If `notebook` fails, that is the result, and no model goes onto the cluster.
