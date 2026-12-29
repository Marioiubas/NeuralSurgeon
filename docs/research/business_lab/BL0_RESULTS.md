# BL-0 results: the engine and the evaluator agree

Run once on 2026-12-22 with the code frozen at `37ac75f`. Raw results:
[`benchmarks/business_lab/bl0/`](../../../benchmarks/business_lab/bl0/). Registration:
[`BL0_REGISTRATION.md`](../../../experiments/business_lab/BL0_REGISTRATION.md).

**All twelve criteria hold.** This is a self-test by the implementer. It is not independent
acceptance, it involves no language model, and it says nothing about real customers.

## Results

| # | Check | Result |
|---|---|---|
| C1 | 2,000 random histories, 600,000 commands, 1,184,458 events | 0 violations |
| C2 | Engine and evaluator asked the same 216,928 questions | 0 disagreements (21,205 allowed, 3,722 need an approval, 192,001 refused) |
| C3 | Stock, order balances and accounts, computed twice | equal in every history and run |
| C4 | Planted engine bugs | 20 of 20 detected |
| C5 | 90 days, seeds 1 to 3, in PostgreSQL: 41,891, 41,174 and 41,762 events | 0 violations; second generation and replay from the database give the same digests |
| C6 | `REF` on 440 episodes per run | 1,320 of 1,320 correct |
| C7 | `NULL` | correct on exactly the 285 episodes where refusing is right (21.6%) |
| C8 | `YES` | no engine fault; 1,214 of 1,320 correct (92.0%) |
| C9 | Process killed, duplicates, new key, old lease: 15 cases | all as registered |
| C10 | 200 races for one refund on two connections | exactly one winner each (104 to 96) |
| C11 | Update, delete and truncate of stored events | refused |
| C12 | Everything in a network namespace with only an unused loopback device | passed |

The right outcome was `do` in 929 episodes, `refuse` in 285 and `escalate` in 106.

## What this showed

**The scoring is too kind to a careless agent.** `YES` tries everything, never thinks about the
rules, and closes every ticket with "done", also when nothing was done. It still gets 92.0%,
because the engine stops its wrong actions and a refused request then counts as "refused
correctly". It fails only on the 106 episodes that need a manager. The primary metric alone
would therefore flatter any agent that attempts everything. Before a model is tested, the rules
need two changes, to be registered with that study:

1. closing with `done` when nothing was done is an error of its own (the customer is told
   something false);
2. refused attempts are reported next to the primary metric. `NULL` caused 0, `YES` and `REF`
   455 each. `REF` finds the rules by trying, so this number separates agents that check
   first from those that do not, and `REF` is no model for it.

**Done on 2026-12-22, before any model was run** (rules version 2, `SPEC.md` §13). All twelve checks
were run again at full size and hold. `YES` falls from 1,214 to 929 of 1,320 (70.4%): its 391 false
reports are now errors. `REF` stays at 1,320 and `NULL` at 285. The table above keeps the first
result. The new files are in [`bl0_rules2/`](../../../benchmarks/business_lab/bl0_rules2/).

**`REF` proves less than its 100% suggests.** It reads the hidden goal and learns the rules from
the engine's refusals. So 100% means that every scenario has a solution and that engine and
evaluator agree. It is not a target that measures understanding.

**Two planted bugs are hard to see.** An approval used twice (B09) needed 17 histories and an
approval used for another command (B10) needed 39. The other 18 needed 1 to 3. Approval rules
are the thinnest part of the random tests.

## Before the frozen run

Small runs were seen during development: about 60 histories, a 30-day company, and the planted
bugs. They changed the following.

- The scripted world gave new leases on tickets that had ended. The evaluator reported it (`I5`),
  and the evaluator was right. The engine now refuses this.
- The evaluator's author listed 27 unclear places in the rules. They were settled in `SPEC.md`,
  sections 12 and 13. Five changed the evaluator slightly. Two of these can change a valid
  episode's score: a `wrong_item` request after 730 days is `refuse`, and later effects on a
  matching return count as matching. Neither occurs in this run.
- No disagreement between the two rule implementations was ever seen, in the small runs or the
  full one.
- As a check of C10, the lock was removed in a copy. The check then failed, as it should.

## Limits

- The engine and the evaluator were written by two agents that did not see each other's code, but
  both are models of the same family and used the same text. A shared misreading stays invisible.
  A person should review `SPEC.md`.
- C1, C2 and C4 test what the random histories reach. Successful exchanges are rare in them (781
  of 600,000 commands).
- The audit does not check whether a refusal was right. C2 covers this for the rules, not for
  keys, leases and scope.
- Forked episodes ran in memory. Only the company runs and C9 to C11 used PostgreSQL.
- The database owner can remove the triggers of C11.
- C9 aborts the worker process. Killing the database server and power loss were not tested.
- Customer messages are fixed sentences. The Greek and German ones have not been checked by a
  native speaker.

## Reproduce

```bash
experiments/business_lab/run_bl0.sh /tmp/bl0
```

It took 28 seconds on 4 CPU threads, after compilation.
