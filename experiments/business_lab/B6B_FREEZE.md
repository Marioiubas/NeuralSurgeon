# B6b: what is frozen, and where the hidden seed comes from

This file is part of the freeze commit of [`B6B_REGISTRATION.md`](B6B_REGISTRATION.md), section 9. Frozen is everything under `crates/`,
`restart/`, `employees/`, `customers/`, `cluster/` and `SPEC.md` **in this commit**. All data are synthetic; this is a self-test on one
machine. It says nothing about real customers (A19).

| Used as it is | SHA-256 of the program, or revision of the model |
|---|---|
| ComputeMesh 1.5.0 (`ab0993a`), `cmesh`, as in B6 | `b788846f292610104f16fc1a09beea897eba1053029adbd9aa018514581e5071` |
| Qwen2.5-1.5B-Instruct (`flow`), revision | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |
| Qwen3.5-4B (`free`), revision | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` |

## The seed

The Go checksum database had 74,878,010 records when this was written. The seed comes from level-0 hash tile
**292495**, which will hold records 74,878,720 to 74,878,975. None of them exists yet:

```bash
curl -sS https://sum.golang.org/tile/8/0/x292/495 -o tile
```

seed = first 12 hexadecimal digits of SHA-256(`b6b-text`), read as a number, where `b6b-text` is
`bizlab-b6b|<this commit>|<SHA-256 of the 8,192 bytes of the tile, in hexadecimal>`.

## The run

```bash
unshare -n python restart/restart_a.py A SEED 120                    # part A: 91 runs
python restart/restart_b.py prepare B SEED 300 40 20                 # tickets and choice, no model: committed before any answer
python restart/restart_faults.py SEED > faults.sha256.json           # committed too
python restart/restart_b.py play B flow calm forget notebook
python restart/restart_b.py play B free calm forget notebook
unshare -n python restart/restart_c.py C SEED flow
unshare -n python restart/restart_c.py C SEED free
```

Part A is counted first, because parts B and C run only if A1 holds. Its raw files are committed before that. The raw files of B
and C are committed before anything in them is counted. Counting: `bizlab marks` (the evaluator), `restart_count.py`, and
again with `restart_recount.py`, which reads only the event logs.

## Made more exact than the registration

- **The script of part A and approvals.** A second request for approval on the same ticket is refused by the rules ("repeated"). The
  script asks again, as registered, and then uses the approval **if it stands in its own conversation**. With the notebook it does; without it,
  it does not.
- **"Comes back" in part A is the worst order.** The new attempt takes the ticket, then the old one goes on until it is turned away, and only
  then the new one goes on. So the old attempt is always first.
- **Every ticket of part B has a company of its own in each arm.** The numbers of new orders stand in the prompts. In one common company
  they would depend on what other tickets did, and the first attempts would not be the same word for word.
- **The accident of part B** kills the process of the first attempts, up to 60 at once, after each of them has stopped at
  its first effect. That process has no model; it plays from the stored answers of `calm`.
- **Random numbers** are drawn from a generator of each answer's own (seed, system, ticket, attempt, number of the answer), one number for each word
  of the vocabulary. What else is in the batch changes them not at all, and the scores only by rounding.
- **Failures of part C wait for a good moment**, up to 45 s in `flow` and 60 s in `free`: until all tickets that will be hit have a
  stored answer (for the database: half of them; after two thirds of the time: one of them), or, for F7, until an answer is awaited.
  Otherwise most would hit tickets that have nothing to lose. If the moment does not come, they strike anyway. They come one after the
  other, with a pause drawn from the seed (5 to 15 s, 30 to 90 s). If the job ends earlier, the rest do not happen, and the report says how many.
- **"A task waits up to five minutes for the model" is read as: for a model that is not there.** Section 6 says why the wait exists: the model
  may be loading. In the trial the 4B model was there, but had a queue, and some answers took up to seven minutes; three tasks gave up and were
  started again for nothing. A question that the model has taken now has 30 minutes. If the model dies, five minutes begin anew.
- **One run may take six hours** (B6: ten minutes). The 4B model needs about five minutes for a ticket.
- **C5** counts attempts that took over after at least one answer had been stored.
- **C7, "went on":** each answer that was awaited when the model died was given later, or its ticket ended.
- **"Without knowing of the first"** is decided from the log of each attempt. If that log were lost, the effect would count as repeated.
- **The clock of the company stands still**, as in B6.

## Trials, all on seed 1

| Trial | What came out |
|---|---|
| Part A, small company, 9 tickets | A1 and A2 **false**: the script asked for approval twice and then closed as refused. Changed as described above, before the next trial |
| Part A, 120 tickets, 91 runs, 3 min 24 s | A1 to A5 true. `notebook`: 0 repeated effects, 612 entries and 426 commands of old attempts refused. `forget`: 186 repeated effects on 31 tickets. K3: 31 repeated effects. K4: 918 late entries found |
| Part B, `flow`, 60 tickets, 20 restarted | V2 to V4 true. Repeated effects: 0 in `forget`, 0 in `notebook`. Right: 19 `calm`, 18 `forget`, 19 `notebook` |
| Part B, `free`, 12 tickets, 8 restarted | V2 to V4 true. Repeated effects: 3 in `forget`, 0 in `notebook`. Right: 8 `calm`, 0 `forget`, 8 `notebook`. 31, 34 and 4 minutes |
| Part B, the script in the place of a model, 120 tickets | `forget` repeats on the same 31 tickets as in part A, `notebook` on none |
| Part C, `flow`, 24 tickets | stopped by its time limit, other work was running. The model server looked for a network that is not there; fixed |
| Part C, `flow`, 120 tickets, 12 failures | stopped after ten minutes by my own time limit with 77 of 120 tickets ended; repeated without the limit: 12 min, 12 of 12 failures, C1 to C4, C6, C7 true, 10 takeovers after a stored answer. That made C5 (30 in three runs) a matter of luck, so failures are now aimed better |
| Part C, `free`, 8 tickets, 8 failures | 48 min. All tickets ended or used up their answers, 0 repeated effects, 10 takeovers after a stored answer, 1 late entry refused (C6 needs 5 over all runs). Three tasks gave up on a slow model; changed as described above |
| Part C, `flow`, 120 tickets, with the better aim | 17 min, 12 of 12 failures, C1 to C4, C6, C7 true, 16 takeovers after a stored answer, 0 repeated effects |
| Regressions: crash cases of B4, storage checks of BL-0 | all true, registered size |

The script system of part B exists only to try the harness. It is not part of the hidden run. **The expectations of the registration stand as they are**;
the trials show that `flow` may have too few repeated effects without the notebook to say anything.
