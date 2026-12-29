# B6c: failures right after an effect, and machines that lose their network. Registered before any of its code

Date: 2026-12-27. The owner asked for this step after [B6b](../../docs/research/business_lab/B6B_RESULTS.md). **Building and running need a
separate yes** (decision D13).

All data are synthetic and all customers are scripts. This is a **self-test** by the authors of the lab. It is no evidence about real customers
and does not satisfy A19. No model is trained, and nothing here can promote one.

**It runs on one computer.** Each "machine" is a network namespace with its own address, its own processes and its own folder. Cables between
them are really cut. Power, disk, clock and kernel are shared. **Two or more real computers stay open** (section 8).

## 1. Question

> A worker has carried out a customer's request. At that moment its machine dies, or loses its network. Another machine goes on. Is the request
> carried out only once, does every ticket end, and can the other machines keep working?

In B6b none of the 80 takeovers on the cluster came after an effect, so its zero repeats there prove nothing. Here the failures are aimed at that moment.

## 2. Found while planning

| # | Finding | Consequence |
|---|---|---|
| 1 | Every command locks the whole run in one transaction (`Worker::locked`). A machine that is cut off **while it holds this lock blocks all others**. With PostgreSQL's settings as they come, the second machine was still waiting when the test gave up after 45 s; the system's own limit here is two hours. With `idle_in_transaction_session_timeout=5s` it went on after 4.0 s, with TCP keepalives of 3+3 s after 5.3 s ([script](cluster/cut_lock.sh), [output](../../benchmarks/business_lab/b6c_planning_cut_lock.jsonl)) | The store sets no such limit today. **This is a fault of the lab, found before the run.** It is repaired first, and a planted fault without the repair shows that the test would find it |
| 2 | Up to now the database was reached through a local socket | No earlier run could lose a connection in the middle and get it back |
| 3 | ComputeMesh calls a worker dead after 15 s without a sign of life. A worker that has lost only the coordinator can still reach the database | Then **two attempts at one ticket are alive at once**. B6b stopped such attempts by hand; no network had caused it |
| 4 | A commit can succeed while its answer is lost. The worker then does not know whether the request was carried out | It needs a moment of its own (M2) |
| 5 | If a worker loses **only the database**, ComputeMesh still sees a healthy worker and gives its ticket to nobody else. The worker itself waits without a limit (read in the code: neither the store nor the desk sets one) | The worker needs a limit of its own, after which it gives up. The next attempt may then start on the same machine |
| 6 | This kernel cannot slow a link down or drop single packets (`netem` is missing) | Only cuts are tested |

## 3. What is built

- **The repair:** the store sets a limit for open transactions on its own sessions, the database gets keepalives, and a worker gives up when the database does not answer for 10 s. `bizlab-spec/4`, the engine's decisions
  and the evaluator do not change.
- **Five machines:** coordinator, database, three workers with two places each. ComputeMesh as in B6b, with its default settings.
- **An aimed failure.** At the chosen moment the attempt reports where it is and waits. The harness then breaks the machine or the cable. The
  worker does nothing else differently, and tickets that are not aimed at never wait.

## 4. Part A: every moment with every failure, scripted worker

The worker is B6b's: after a restart it always takes another way and, if it has not been given the result, does everything again.

| Moment | |
|---|---|
| M1 | the effect is written, its transaction is open and holds the lock |
| M2 | the commit has reached the database, the answer is lost on the way back |
| M3 | the worker has the engine's answer and has not stored it |
| M4 | the results are stored, the ticket is still open |

| Failure | |
|---|---|
| X1 | the machine and all its processes are killed |
| X2 | both cables are cut and come back after the ticket has ended elsewhere |
| X3 | only the coordinator is lost, the database is not |
| X4 | only the database is lost, for 30 s; the coordinator is not |
| X5 | both are cut for 3 s, less than any limit |

That makes 20 cells with 12 aimed tickets each, in arm `notebook`. X1 with M2 means that the machine dies after the commit. `forget` plays the 12 cells
of M2 to M4 with X1 to X4, 4 tickets each, to show the danger. All tickets come from one hidden company of 480; the choice and the order follow from the seed.

| # | Criterion |
|---|---|
| A1 | `notebook`: 0 repeated effects, every ticket ends, all are scored correct, 0 violations |
| A2 | **the failures hit.** In each cell with X1 to X3, at least 10 tickets were taken over by **another machine**; with X4, by a later attempt on any machine. For M2 to M4 this was after the effect, by the log. A cell below that is "not shown" |
| A3 | in X3, at least 10 old attempts were alive while the new one worked, and every later command or entry of theirs was refused or was an exact repeat |
| A4 | `forget`: at least 8 tickets with a repeated effect. Otherwise A1 proves nothing |
| A5 | while a machine is cut off, no command of another machine waits more than 15 s for the lock |
| A6 | planted faults are caught: **K5**, the store without the repair, breaks A5; **K4** of B6b, an entry without a look at the lease, is found under X3 |

A repeated effect is defined as in B6b, section 4. It is counted from the logs by a program that uses neither engine nor evaluator, and again by a second one.

## 5. Part B: the same with models

Arm `notebook` only, failures X1 to X3 at M2 to M4, in turn. Unchanged systems of B6b.

| | Tickets | Aimed |
|---|---:|---:|
| `flow` (1.5B, fixed steps) | 120 | 36 |
| `free` (4B, chooses every step) | 30 on which the shop's rules allow a second effect | up to 18, each on the first effect of a ticket |

| # | Criterion |
|---|---|
| B1 | 0 repeated effects, 0 violations, no stored answer asked for again |
| B2 | takeovers by another machine after an effect: at least 24 in `flow`, 9 in `free`. Below that: "not shown" |
| B3 | every ticket has ended or used up its 12 answers |

How many tickets are right is reported and not compared.

## 6. Answers in words, fixed now

| If | Then |
|---|---|
| A1 to A6 hold | "On one computer with separated networks, a request was carried out once although the machine died or was cut off right after it, at every moment tried" |
| B1 to B3 hold | "The same held for these two systems with models" |
| A2, A3 or B2 missed | "not shown" for that cell or system, never "passed" |
| A1 or B1 broken | the notebook or the lease is not safe under this failure. That is the result; B does not run if A1 is broken |

**Never in these words:** "on several machines", "exactly once in general", "ready for real customers".

## 7. Procedure

Build, trials on seed 1 only, all disclosed. Freeze in one pushed commit; hidden seed as in B6b with the word `bizlab-b6c`. Digests of tickets, choice and
failures are committed before the run. A, then B, once each. Raw files are committed before anything is counted. A run that the harness breaks is kept
and reported beside its repeat. Memory guards stay on; if the 4B does not fit, `free` is "not run".

**Time, estimated and not measured:** part A about an hour, because each takeover waits 15 s or more. Part B two to four hours, nearly all of it `free`. No paid computing.

**Expected:** A1 holds. Most in doubt are A3 (a stopped attempt may wake too late to try anything) and M1 with X2 (what the old attempt does when its session has been ended by the
database). `free` may miss B2, because tickets are few.

## 8. Left out

- **Real computers.** The same harness could run on two or more machines that the owner names and permits. That would be a run of its own, and only it may use the words "on several machines".
- A slow or lossy network, a lost disk, a power cut, clocks that differ, two databases, a failing coordinator during a cut.
- `forget` with models: B6b measured it.
