# B6: connections to ComputeMesh, Sandbox and Chronos, registered before any B6 code

Date: 2026-12-25. The owner asked for the plan and the success criteria first. **Building and running need a separate yes**
(decision D11).

All data are synthetic. This is a **self-test** by the authors of the lab. It is no evidence about real customers and does
not satisfy A19. **No language model takes part**, so nothing here says how well a system understands or decides. The
configuration of record, the 0.90 floor and the promotion code are not changed.

## 1. Question

> If the lab's episodes run as jobs on several workers and one database, and workers, the coordinator or the database
> fail in the middle, does every ticket still end correctly and exactly once?

Two smaller questions: can an agent inside Sandbox use the lab's tools and nothing else? Does Chronos accept the lab's
fault schedules, and what does its model predict?

**One machine only.** Everything runs in one Linux container: several processes, several OS users, one PostgreSQL,
connections over loopback. "Several machines on one database", as the roadmap says, is **not** shown by this, whatever
the result.

## 2. Found while planning, before any B6 code

Three things in the lab would break the first job. The first was tried in a throwaway program, the other two were read
in the code.

| # | Finding | Consequence |
|---|---|---|
| 1 | A refusal is remembered under its command key, also `stale-lease`. If an old worker comes too late with key `k`, it is refused. The new worker then gives the same command with `k` and gets **the old worker's refusal** back, for ever | The ticket cannot be finished. B4 did not see it: there the new worker had finished before the old one came back. B4's results stand for what they tested |
| 2 | The customer's first message and the customer's decision have no key | A restarted worker would write them twice |
| 3 | A worker loses its place when it dies; only commands can be repeated safely | It has to start the episode again from step 1 and reach the same point by repeating keys |

ComputeMesh 1.5.0 was tried with a shell script that prints a line every half second, four tasks on two workers:

- **Worker killed (one try):** its two tasks went on to their end, 1.8 s more. Both were then run a second time in full.
- **Worker alone frozen for 22 s (two tries):** its two tasks went on all that time, although the coordinator had given the
  worker up after 15 s. Both were run again in full. In the second try both were killed when the worker woke up, as the
  documents say. In the first try one of them lived 6 s longer; why is not known.

So the same episode really is worked on twice. ComputeMesh promises "at least once"; the lab's engine has to make it
"with one effect".

## 3. What is built

### N4, a change of the rules: `bizlab-spec/4`

A `stale-lease` refusal carries **no command key**, as `key-reuse` already does. The key stays free for the worker that
holds the ticket. Everything else in the rules stays. `SPEC.md` first, then the engine; the evaluator by a separate
agent that sees only `SPEC.md`, `crates/log` and `crates/eval`, as in B4b.

### N5, starting an episode again

- **Each attempt takes a new lease.** From then on the attempts before it are refused.
- The customer's first message is written only if the ticket has none, and the customer's decision only if the approval is
  undecided. Both are checked in the transaction that writes them.
- The key is `<episode>/<step>`. It never contains the attempt, the worker or the time.
- A worker that is refused with `stale-lease` stops with an error, and so does one that loses the database. It repeats
  nothing by itself; ComputeMesh gives the task out again. If the ticket has already ended, the attempt ends successfully
  without writing anything.

**A limit of this:** it works because the script takes the same steps each time. A language model may decide
differently after a restart; its answers would have to be stored before they are acted on. That is not built here.

### Programs

| Part | What |
|---|---|
| `bizlab work` | one attempt at one episode, the script `REF`, against PostgreSQL |
| `bizlab mcp` | the 14 tools of `support` for one ticket, as an MCP server on standard input and output |
| a runner | starts the cluster, submits through the existing `neuralsurgeon.personalize.computemesh`, carries out the faults, collects |
| a counter | finds duplicates from the raw log alone, apart from the engine and the evaluator |

The other projects are used **as they are**: ComputeMesh 1.5.0 (`ab0993a`), Sandbox `bcc877a`, Chronos `1942644`, each built
from its own source. If one of them has a fault, it is reported and not patched.

## 4. Part A: ComputeMesh and failures

**Set-up.** The 90-day company of the seed is written into PostgreSQL. Then 120 tickets are opened at its end, drawn by the
code that draws goals today. Tickets that share an order with an earlier one, or want a product that an earlier one
wants, are drawn again. So the tickets do not depend on each other, and the right outcome does not depend on
the order in which they are handled. One job of 120 tasks; one coordinator, three workers with two places each, under
an OS user of their own; `--attempts 10`. Before each step a task waits 200 to 600 ms, drawn from the seed, as a
model would. The whole cluster runs in a network namespace that has only loopback.

| Condition | What happens during a run | Times per run |
|---|---|---:|
| F0 | nothing | – |
| F1 | a worker is killed (`SIGKILL`), **its tasks live on**; a new worker starts after 5 s | 8 |
| F2 | a worker and its tasks are killed, as when a machine fails; a new one starts after 5 s | 8 |
| F3 | a worker and its tasks are frozen. When the first of its tickets has a new lease, its tasks go on, and the worker 2 s later | 4 |
| F4 | the coordinator is killed and started again after 5 s | 4 |
| F5 | all connections to the database are cut by the server | 4 |
| F6 | PostgreSQL is stopped without a shutdown (`immediate`) and started again | 4 |

Which worker and when is drawn from the seed. Five runs per condition, each on a fresh copy of the company: 35 runs.

**A hit:** an attempt had already written something, the ticket had not ended, and a later attempt took it over.

| # | Criterion |
|---|---|
| C1 | Every job ends as `succeeded` and durable, and all 120 tickets of each run have ended |
| C2 | **0 duplicates** in all runs: no key with two main events; for each ticket one first message, at most one decision per approval, at most one return, exchange or reorder, one end |
| C3 | The evaluator finds 0 violations in all logs and scores every ticket as correct |
| C4 | One undisturbed process gives the commands again in the order in which they took effect. It gets the same main events and the same business state |
| C5 | At least 20 hits in each of F1 to F6 |
| C6 | At least 10 commands of an old attempt arrive after the new lease and are refused, in F1 and F3 together |
| C7 | Both controls below are caught |

**Controls,** on F1 and F3, two runs each (8 runs). They must fail:

- **K1:** the key contains the attempt. The counter must find at least one duplicate.
- **K2:** the rule of today, without N4. At least one ticket must stay unfinished or end wrongly.

**If C5 or C6 is missed** for a condition, it gets up to five more runs from the same seed, decided by the number of hits
alone. If it is still missed, that condition is "not shown", not "passed". If C7 fails, the counter is not trusted and
part A shows nothing.

**Answer in words, fixed now.** C1 to C7 all hold: "on one machine, with a scripted worker, every ticket ended correctly and
once in every failure tried". Anything else: which condition failed and how, first in the report.

Reported without a criterion: seconds per run, attempts per ticket, time from fault to takeover, database size.

## 5. Part B: Chronos

Chronos simulates infrastructure and knows nothing about the business. The lab writes each schedule of F1 to F4 as a file in
Chronos' own format, and Chronos runs it on its model of ComputeMesh. **Its newest model is of ComputeMesh 1.3.0, not
1.5.0.**

| # | Criterion |
|---|---|
| H1 | Chronos reads all 20 files unchanged, its own checks pass, and it verifies its evidence |
| H2 | The faults in the file and the faults carried out are the same: kind, target, order; times within 1 s, except the end of F3, which waits for an event |

Reported next to each other without a criterion: finished tasks and lost attempts, in the model and in the real run. They
may differ: the model is of an older version, and its tasks are of random length.

F5 and F6 are not in it, because its model has no database. **What Chronos says is a simulated result** and no evidence for
part A. `ARCHITECTURE.md` said that Chronos supplies the schedules. In fact the lab draws them and Chronos checks them.

Chronos is a private repository without a licence for others. Until its owner decides otherwise, the public repository gets
the lab's own list of faults, the digests of the Chronos files, and whether H1 held. The files and the program that writes them
stay out.

## 6. Part C: Sandbox

An agent runs inside Sandbox and reaches the lab only through `broker mcp connect`. The agent is a script that gives the
tool calls recorded from `REF`. **The server keeps the episode in memory, as `bizlab serve` does.** Sandbox lets out only HTTPS,
so a server inside it cannot reach PostgreSQL. Parts A and C are therefore not tested together.

| # | Criterion |
|---|---|
| S1 | `broker doctor` reports every required layer. If not, part C is "not run". Nothing is switched off to make it run |
| S2 | Before approval the server is refused. After it, the agent sees exactly the 14 tools of `support` |
| S3 | 20 episodes through Sandbox give byte for byte the same event logs as the same calls without it |
| S4 | All of these are refused: the three tools of other roles, a tool that the policy denies, and a `refunds.issue` that waits for approval of the single call (10 tries each) |
| S5 | After one byte of the server's program is changed, it is not started |
| S6 | From inside, the agent cannot read the file with the goals, write the server's program, or open a connection to the database. The same three attempts succeed outside, so they are real attempts |

**The approval is a person's act.** Here a script gives it, in a throwaway account that is deleted afterwards, as Sandbox's own
tests do. This needs the owner's yes (D11). It approves nothing outside the test.

## 7. Left out

- **AegisQ:** its human reviews (P0a, P0b, G-CRYPTO, G-SEC) are open. The lab claims no protection by it.
- **Constellation:** no use in the lab.
- **Language models** and the free agent; see N5.
- Real separate machines, a cut or slow network between them, clocks that differ, a full disk, a lost disk, a
  second PostgreSQL that takes over.
- ComputeMesh with `--isolation broker`, that is Sandbox around each task.

## 8. Procedure

1. Rules, engine, evaluator. Then BL-0, B4's crash cases and B4's attacks again on seed 1, all with their old criteria. The
   digests of the test company change with the version and are renewed.
2. Build the programs. Trials on the small company and seed 1 only; everything seen is disclosed. Tests without a cluster
   run in CI.
3. Freeze in one pushed commit that names a later tile of the Go checksum log. Seed = first 12 hexadecimal digits of
   SHA-256(`bizlab-b6|<freeze commit>|<SHA-256 of the tile>`). All seeds used before are spent.
4. Commit the digests of tickets and fault schedules. Then run A with its controls, B and C once.
5. Commit all raw files (logs, job documents, times of the faults) before anything is counted. Then count and report. The
   set is then spent. Tokens and keys of the test cluster are not stored.

If a fault of the harness forces a repeat, both runs are kept and reported. If the engine fails a criterion, that is the
result; a corrected engine needs a new registration and a new seed.

**Time:** a run of part A should take one to two minutes, so 43 runs take about an hour and a half, one after another. B and C
take minutes.

## 9. Seen before, and expected

Seen: everything in B4 and B4b; the probes of section 2; four trial schedules that Chronos read and passed; that
`broker doctor` finds every required layer in this container after `bubblewrap` was installed. No episode has run on
ComputeMesh, and no lab tool in Sandbox.

Expected: C1 to C4 hold, both controls are caught, S1 to S6 hold. The most likely misses are C5 in F1, because a task that
lives on may finish before it is taken over, and a surprise in the existing adapter, which has never spoken to a live
coordinator.

## 10. What follows

Nothing is promoted, and all holds stay. If everything passes, the lab can spread scripted work over several processes. The
roadmap's exit criterion (a real worker is killed, the task finishes, no duplicate effect) is then met **on one machine**. Model
workers and real separate machines each need their own step. No other project is asked to change anything.
