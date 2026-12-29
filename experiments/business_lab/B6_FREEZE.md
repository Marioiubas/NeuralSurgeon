# B6: what is frozen, and where the hidden seed comes from

This file is part of the freeze commit of [`B6_REGISTRATION.md`](B6_REGISTRATION.md), section 8. Frozen is everything under
`crates/`, `cluster/` and `SPEC.md` **in this commit**. All data are synthetic; this is a self-test on one machine.

| Used as it is, built from its own source | SHA-256 of the program |
|---|---|
| ComputeMesh 1.5.0 (`ab0993a`), `cmesh` | `b788846f292610104f16fc1a09beea897eba1053029adbd9aa018514581e5071` |
| Sandbox (`bcc877a`), `broker` | `6cbaf027842822f486ff917f021a70bacbf82240fd36ff50a232026990bc1c26` |
| `brokerd` | `8d2773cc37fbde9bf45b8ede412fc548914a9c245b0e3333e78e42e70380adb0` |
| `broker-sandbox-shim` | `f0c9821e9cb53d09ed2c78fd074bf29697b396b422f2396934dd5cc280c74588` |
| Chronos (`1942644`), `chronos` | `418b9f3165a3835e60985844cbdf700c64338a1022ef85ab3c48580423ceb432` |
| The program that writes the files for Chronos (kept outside this repository) | `d9760177a1f36e8280d997a6df1cfe9390aed2b8c6392c1fa755b7fe6088bef4` |

These are digests of a "tree" of one file, as `computemesh.tree_digest` makes them.

## The seed

The Go checksum database had 74,853,096 records when this was written. The seed comes from level-0 hash tile
**292396**, which will hold records 74,853,376 to 74,853,631. None of them exists yet:

```bash
curl -sS https://sum.golang.org/tile/8/0/x292/396 -o tile
```

seed = first 12 hexadecimal digits of SHA-256(`b6-text`), read as a number, where `b6-text` is
`bizlab-b6|<this commit>|<SHA-256 of the 8,192 bytes of the tile, in hexadecimal>`.

## The run

```bash
python cluster/cluster_faults.py SEED > faults.sha256.json          # committed before the run, with the digest of the tickets
unshare -n python cluster/cluster_run.py OUT SEED 120               # 43 runs
python cluster/cluster_count.py OUT                                 # looks only at hits: which runs come on top
python cluster/sandbox_run.py OUT_C SEED 120 20                     # part C
```

Then everything raw is committed, and only then `bizlab judge`, `cluster_count.py OUT JUDGE` and `sandbox_count.py` run.
`cluster_count.py OUT` prints nothing but the names of further runs, so it may run before that commit.

## Made more exact than the registration

- **When faults come.** First one 1 s after the job was given, then every 5.5 s (F1, F2), 11 s (F3), 12 s (F4) or 8 s (F5, F6),
  each moved by chance by up to 0.4, 2, 2.5 and 2.5 s. If a job ends earlier, the faults that are left do not happen; the report
  says how many.
- **F3: freezes overlap.** A freeze lasts about 20 s, because ComputeMesh waits 15 s. One after another, four would take longer
  than the job. So the machines take turns and up to two are frozen at once.
- **A hit** counts from the first message of the customer, which the first attempt writes together with its lease. The
  report also gives the stricter number: attempts taken over after at least one answered command.
- **K2 counts only unfinished tickets.** The evaluator rejects the old kind of refusal, and with it every ticket of the log. That
  would make "ends wrongly" true without looking.
- **C4:** the log holds digests of commands. The judge recognises each one among the few commands that the script can give for the
  goal. Lease numbers are left out of the comparison of the states, because a calm run needs one lease only.
- **The clock of the company stands still** during a job. Return windows cannot run out while tickets wait.
- **H1, "its own checks pass"** means Chronos' verdict, that is its invariants. Its file also lists hypotheses about ComputeMesh, for
  example that no task outlives its worker. One of them fails in the model under F1, as it did in the real cluster.
- **S4:** the denied tool is `catalog.search`. The strict rules are on a second entry for the same server, because a denied
  tool is not shown and S2 wants all 14.
- **S6** tries the database in two ways, by socket and by network. Server and agent run under the same account, so file rights do not
  keep them apart. Sandbox has to.

## Added before the freeze

1. **K1 may get four more runs on F1.** Most repeated work is stopped by the shop's own rules: a second return of the same
   units is refused, and the ticket then ends wrongly but nothing is there twice. Only a reorder, or a return of a part, can
   really happen twice. By the trials I estimate about one chance in eight that four runs show no duplicate. If so,
   K1-F1-2 to K1-F1-5 follow. **The report says what C7 is with the registered four runs alone, and with the additional ones.**
2. **A worker that fails waits 2 s before it says so** (exit code 1, for example when the database is away). See below.

## Seen during development

Small company and seed 1 only, 9 to 80 tickets. On the full company only the engine ran: the regressions, and once the drawing of
120 tickets for seed 1, to see that there are enough independent ones.

**Regressions, seed 1 at full size, all with their old criteria: passed.** BL-0 (C1 to C11), B4 (D1 to D5, P7, A1 to A5); summaries in
`benchmarks/business_lab/b6/regression/`. The control with planted defects now has 26 instead of 25, because K2's old rule is planted there
too. With the version string set back, the test company has its old digest: nothing else changed it.

| Trial | Runs | What was seen |
|---|---|---|
| 1 | F0, F1; 12 tickets | right, and the existing ComputeMesh adapter worked at once |
| 2 | F0, F1, F3 to F6; 50 tickets | F0 to F5 right. **F6 failed:** three tickets never finished. PostgreSQL was away for 0.2 s, a new attempt fails within 3 ms, and ComputeMesh gives it out again at once, so all ten attempts were over before the database was back. Freezes one after another came too late |
| 3 | F1 to F6, K1 and K2 once on F1 and F3; 80 tickets, schedule as above, still without the pause | F1 to F5 right, F6 failed in the same way. K1: one duplicate (on F3), three and two tickets ended wrongly. K2: seven and three tickets never finished |
| 4 | F6, F1, F2, F5, F3, K2 on F1; 80 tickets, with the pause | F6, F1, F2, F5 and F3 right, no duplicate. K2: seven tickets never finished |
| Sandbox | 4 and then 20 episodes | S1 to S6 hold. Before that, two mistakes in the harness: the account's home was closed to PostgreSQL, and the judge took answers in the order in which they came, although refusals overtake answers |
| Chronos | 20 files for seed 1 | read and verified, no invariant broken |

**What the failure of F6 means:** ComputeMesh 1.5.0 has no waiting time between the attempts of a task. That is not a fault against its
documents, but whoever uses it with a database has to wait on their own side. Hits per run with 80 tickets: 7 to 24, in F3 only 4. So C5
is most in doubt for F3, not for F1 as the registration guessed.

**The evaluator** was changed by a separate agent in a folder with only `SPEC.md`, `crates/log` and `crates/eval`: one line and its tests.
It named five unclear places. One is now in `SPEC.md`, section 12: a late command on an ended ticket is refused with
`stale-lease`, because the lease is checked first. Nothing contradicted the engine.

**A check of B4 was widened.** L2 lists every program that the lab's Python code may start. The two harnesses of B6 start more
(PostgreSQL, ComputeMesh, Sandbox, and the commands for the account). Each of them is now listed word for word for these two
files only, and a test compares the list with what is started. No model takes part in B6.

**BL-3 and BL-3b** compare the rules they ran under with those in the repository. They can be recounted at their own commits
(up to `4a0e820`), not at a later one, because the rules now have version 4.
