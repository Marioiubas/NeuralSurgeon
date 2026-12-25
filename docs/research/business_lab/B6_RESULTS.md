# B6: every ticket ended correctly and once, in every failure tried, on one machine

Run once on 2026-12-25 on a hidden seed, with the code frozen at `f1d4df7a`. Registration:
[`B6_REGISTRATION.md`](../../../experiments/business_lab/B6_REGISTRATION.md). Freeze and seed rule:
[`B6_FREEZE.md`](../../../experiments/business_lab/B6_FREEZE.md). Files:
[`benchmarks/business_lab/b6/`](../../../benchmarks/business_lab/b6/).

**C1 to C7 all hold. In the words fixed before the run: on one machine, with a scripted worker, every ticket ended correctly
and once in every failure tried.** H1, H2 and S1 to S6 hold too.

**Not shown:** several real machines, a slow or cut network between them, and workers that are language models. A model may decide
differently when it starts again; the script always decides the same.

This is a self-test by the authors of the code. Nobody has accepted it independently. All of it is synthetic
simulation, it is no evidence about real customers, and A19 stays open.

## Part A: jobs on ComputeMesh, with real failures

Three workers, one coordinator and one PostgreSQL ran 120 tickets per run (66 returns, 28 reorders, 26 exchanges). Five runs per row.

| | What failed | Failures | Tickets taken over | of these after an answered command | Late commands refused | Duplicates | Median seconds per run |
|---|---|---:|---:|---:|---:|---:|---:|
| F0 | nothing | 0 | 0 | 0 | 0 | **0** | 42 |
| F1 | a worker is killed, its tasks live on | 40 | 51 | 46 | 46 | **0** | 55 |
| F2 | a worker and its tasks are killed | 40 | 68 | 40 | 0 | **0** | 56 |
| F3 | a worker is frozen and comes back late | 20 | 29 | 18 | 10 | **0** | 110 |
| F4 | the coordinator is killed | 20 | 109 | 75 | 0 | **0** | 76 |
| F5 | all database connections are cut | 20 | 108 | 83 | 0 | **0** | 56 |
| F6 | the database is stopped hard | 20 | 105 | 79 | 0 | **0** | 56 |

| # | Criterion | Result |
|---|---|---|
| C1 | every job succeeds, every ticket ends | 35 of 35 jobs, 4,200 of 4,200 tickets |
| C2 | no duplicates | 0. A few separate lines of code, written after the run, count the same: 2,590 returns, exchanges and reorders, none twice |
| C3 | evaluator | 0 violations, 4,200 of 4,200 tickets correct |
| C4 | a calm run ends in the same state | 35 of 35 |
| C5 | at least 20 tickets taken over in each of F1 to F6 | 29 to 109. No further runs were needed |
| C6 | at least 10 late commands refused | 56 |
| C7 | the planted faults are caught | both, with the four registered runs of each |

**The planted faults.** *K1* gives every attempt its own keys: 3 tickets had a second return or reorder, all in one of the four runs. *K2* is
the old rule before N4: all four jobs failed, and 31 tickets never finished. So the gap found while planning was real, and
`bizlab-spec/4` closes it.

**What the zero is worth.** 470 tickets were taken over and none ended twice. If they were independent draws, the 95% upper limit
would be about 0.6%. They are not quite independent, since one failure hits several tickets. Most repeats would also be stopped by the
shop's own rules, without any key: K1 had 33 takeovers and 3 duplicates.

**Only two of the checks see a duplicate.** In the K1 run with three duplicates, the audit found no violation and the calm run ended the same,
because the second order was an allowed command in itself. The counter (C2) and the scores (C3) saw it. C4 alone would prove
nothing here.

**Time.** From the failure to the new attempt: median 0.7 s to 0.9 s after a kill (F1, F2). After a freeze the median was 41 s
and the longest 66 s, because ComputeMesh waits 15 s before it gives a worker up and the tasks then queue. This is why F3 takes
twice as long. For F4 to F6 this time was not measured. Attempts per ticket: 1.05 to 1.18 with failures, 1.00 without.
The database had about 54 MB in every run.

## Part B: Chronos

| # | Criterion | Result |
|---|---|---|
| H1 | Chronos reads the 20 files unchanged, its own checks pass, it verifies its evidence | holds |
| H2 | the failures in the file and those carried out are the same | holds: same kind, target and order; the times agree to 0.01 s |

This is a **simulated result**, from a model of ComputeMesh 1.3.0; the real one was 1.5.0. Next to each other, sums of five runs:

| | Attempts repeated in the model | Tickets taken over in the real runs |
|---|---:|---:|
| F1 | 45 | 51 |
| F2 | 50 | 68 |
| F3 | 38 | 29 |
| F4 | 123 | 109 |

All tasks finished in both. In F1 the model breaks one of its *hypotheses*, not an invariant, in all five runs: tasks outlive their
worker. That happened in the real runs too, and the 46 refused late commands come from there.

The files and the program that writes them stay out of this repository, because Chronos is private. Published are digests, verdicts
and these numbers.

## Part C: Sandbox

| # | Criterion | Result |
|---|---|---|
| S1 | every required layer works | holds |
| S2 | refused before approval; then exactly the 14 tools of support | holds |
| S3 | 20 episodes give the same logs, byte for byte, as without Sandbox | holds, 66 calls |
| S4 | tools of other roles, a denied tool and a held refund are refused | holds, 5 kinds with 10 tries each |
| S5 | the server does not start after one byte of it was changed | holds |
| S6 | from inside, no access to the hidden goals, the program and the database | holds; the same attempts succeeded outside |

A script gave the approval, in an account that was deleted afterwards (D11). In real use a person must give it. No model tried to
break out; these are fixed attempts.

## What was learnt for others

- **ComputeMesh 1.5.0 gives a failed task out again at once.** In the trials a database outage of 0.2 s used up all ten attempts of three
  tickets. The lab's worker therefore waits 2 s before it reports a failure. F6 passes **with** this pause; without it, it failed
  in both trials.
- **It runs a task at least once, not exactly once.** The lab's engine makes the effect happen once, with stable keys and the lease.
- Nothing was changed in ComputeMesh, Chronos or Sandbox, and nothing was sent to them.

## Deviations

- After the freeze and before the seed existed, four runs were made on the **full-size** company with the known seed 1. The registration
  allows trials on the small company only. All four were right, and nothing was changed.
- After the freeze, tests of BL-3 and BL-3b were corrected: they expected the rules of B5 in the newest commit. The frozen parts (`crates`,
  `cluster`, `SPEC.md`) stayed as they were.
- The freeze allowed K1 four more runs. They were not needed.
- Everything that the freeze made more exact than the registration is listed there.

The seed 91067843805470 is spent.

## What follows

The exit criterion of the roadmap (a real worker is killed, the task finishes, no duplicate effect) is met **on one machine**, as a self-test.
"Several machines on one database" stays open. Nothing is promoted, and every hold stays.
