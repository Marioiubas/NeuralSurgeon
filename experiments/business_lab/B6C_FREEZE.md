# B6c: what is frozen, and where the hidden seed comes from

This file is part of the freeze commit of [`B6C_REGISTRATION.md`](B6C_REGISTRATION.md), section 7. Frozen is everything under `crates/`, `cut/`,
`restart/`, `cluster/`, `employees/`, `customers/` and `SPEC.md` **in this commit**. All data are synthetic. This is a self-test on **one
computer** with separated networks. It says nothing about several real machines, and nothing about real customers (A19).

| Used as it is | SHA-256 of the program, or revision of the model |
|---|---|
| ComputeMesh 1.5.0 (`ab0993a`), `cmesh`, as in B6 and B6b | `b788846f292610104f16fc1a09beea897eba1053029adbd9aa018514581e5071` |
| Qwen2.5-1.5B-Instruct (`flow`), revision | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |
| Qwen3.5-4B (`free`), revision | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` |

## The seed

The Go checksum database had 75,029,669 records when this was written. The seed comes from level-0 hash tile
**293088**, which will hold records 75,030,528 to 75,030,783. None of them exists yet:

```bash
curl -sS https://sum.golang.org/tile/8/0/x293/088 -o tile
```

seed = first 12 hexadecimal digits of SHA-256(`b6c-text`), read as a number, where `b6c-text` is
`bizlab-b6c|<this commit>|<SHA-256 of the 8,192 bytes of the tile, in hexadecimal>`.

## The run

```bash
python restart/restart_b.py prepare A0 SEED 640 30 0 && python cut/cut_plan.py a A0 SEED > plan-a.json   # committed before any run
python restart/restart_b.py prepare B0 SEED 300 30 0 && python cut/cut_plan.py b B0 SEED > plan-b.json   # committed too
cut/run_a.sh A plan-a.json SEED 640
unshare -n python cut/cut_run.py B plan-b.json SEED 300 -- flow free
```

Part A is counted before part B starts, because B runs only if A1 holds; its raw files are committed before that. The raw files of B are committed
before anything in them is counted. Counting: `cut/marks.sh` (the evaluator), `cut_count.py`, and again with `cut_recount.py`, which reads the event
logs and the list of rounds.

## Changed, before any hidden data

- **640 open tickets instead of 480.** A perfect reader has an effect on only 258 of 480 tickets of seed 1, and the plan needs 296: 240 for `notebook`, 48 for `forget`,
  8 for the planted faults. Every other ticket is played beside an aimed one.
- **`forget` gets tickets on which the rules of the shop allow a second effect.** On others it could not show the danger however careless it was.
- **Part B plays 120 and 30 tickets out of a company with 300**, for the same reason. `flow` is aimed at tickets on which a perfect reader has an effect.
- **`flow` is aimed at 54 of its 120 tickets instead of 36.** The bar of B2 stays at 24 takeovers. On the spent seed of B6b the 1.5B acted on 129 of the 184 tickets that asked for it (70%). With 36 it
  would have missed B2 in one of four runs by chance alone. More aimed failures also make B1 harder to pass.

## Made more exact than the registration

- **One ticket after the other.** Each cluster plays one aimed ticket at a time; as soon as the machine has been hit, other tickets are given out as well.
  Four clusters, each with its own database, run beside each other in part A. ComputeMesh decides which machine gets a ticket.
- **When the old attempt goes on:**

| | |
|---|---|
| X1 | never. The cables are cut first, so the kernel cannot say goodbye for the dead machine; then all processes of the machine are killed |
| X2 | when the cables are back, that is after the ticket has ended elsewhere |
| X3 | **the worst order:** when the other machine has taken the ticket. The new attempt then waits until the old one is gone, so the old one always acts first |
| X4, X5 | at once, into the cut |
| M2, always | at once: the commit goes out, the database's answers are dropped on their way, and when the effect stands in the log the cables are cut. In X3 the database stays reachable, so there the one connection is destroyed, together with the answer |

- **A5 is measured in two ways:** every half second another machine takes the same lock as every command does, from the cut until the round is over; and
  every question that a worker on a machine that was not hit asks the database during the cut.
- **The store's limits:** 5 s for an open transaction in which nothing happens; 3 s of silence and three probes, or 6 s without a receipt, for the database; 10 s for the worker,
  5 s to connect. A worker that only waits for the lock hears the database and does not give up.
- **A worker does not connect again.** Its attempt fails, and ComputeMesh starts another one, up to ten.
- **K4** plays M3 and M4 under X3, **K5** M1 under X1 and X2, four tickets each. In K5 the harness ends the stuck transaction after 60 s.
- **The model runs on the machine of the database.** So X3 leaves it reachable, X2 does not.
- **A3** counts attempts whose process was still running when the other machine had taken the ticket. ComputeMesh itself ends a worker's tasks after 20 s without a word from the
  coordinator, and gives the ticket to another machine at about the same time. So in part B some old attempts are dead before they are replaced. This is recorded (`old_killed`), and no criterion of part B depends on it.
- **B2:** if a model has no effect on an aimed ticket, that round is a miss. No other ticket takes its place.
- **A round is given up** after 30 s without its moment and 120 s without an end in part A; 5 and 10 minutes in `flow`, one hour each in `free`.

## Trials, all on seed 1

| Trial | What came out |
|---|---|
| Six rounds on a small company | every moment and failure as meant |
| The store alone, two machines, no cluster (`cut_quick.py`, in CI) | with limits the other machine went on after 5.0 s and the first worker gave up; K5: neither within 15 s |
| Part A with one ticket in each cell, 4 min | A1 to A6 true at a threshold of 1. `notebook`: 0 repeated effects on 40 tickets, 16 takeovers. `forget`: 12 of 12 tickets with a repeated effect. Longest wait for the lock 4.95 s; K5: 60 s; K4: 6 late entries found |
| Part B, `flow`, 9 aimed rounds | 6 takeovers elsewhere after an effect. Three rounds missed, all in M4: the 1.5B had passed the ticket on. 0 repeated effects on 13 tickets |
| Part B, `free`, 3 aimed rounds | 3 takeovers elsewhere after an effect, 0 repeated effects on 6 tickets |
| Four cells of part A again, 12 rounds, with the harness corrected | as meant. Before, it waited 60 s for the farewell of attempts that ComputeMesh had killed |
| Regressions: BL-0, B4, B6 and B6b at their small size, all Rust tests | all true |

## Added after the run

`flow` has no moment M4: its last answer acts and closes the ticket in one step. The 18 rounds aimed there could not count, and no trial had reached that place.
See [the results](../../docs/research/business_lab/B6C_RESULTS.md).
