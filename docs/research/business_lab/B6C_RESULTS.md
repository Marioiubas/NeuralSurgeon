# B6c: a machine dies or is cut off, and the request is still carried out once

Run once on 2026-12-27 on a hidden seed, with the code frozen at `cb08726`. Registration:
[`B6C_REGISTRATION.md`](../../../experiments/business_lab/B6C_REGISTRATION.md). Freeze and seed rule:
[`B6C_FREEZE.md`](../../../experiments/business_lab/B6C_FREEZE.md). Files:
[`benchmarks/business_lab/b6c/`](../../../benchmarks/business_lab/b6c/).

**A1 to A6 hold, and B1 to B3 hold for both models.** In the words fixed before the run: on one computer with separated networks, a request was carried
out once although the machine died or was cut off right after it, at every moment tried. The same held for these two systems with models.

Three limits belong to that sentence:

- **40 takeovers could have shown a repeat, not 185.** A machine took over after an effect 144 times in part A and 41 times in part B. On most of these tickets the
  shop's rules refuse a second effect anyway. It was possible on 16 in part A, 9 with the 1.5B and 15 with the 4B. None was repeated. With 0 of 40, a true
  rate up to about 7% would still fit (95%).
- **For the 1.5B only two of the three moments exist.** I planned M4 for it and that was a mistake, see part B.
- **It was one computer.** Each machine was a network namespace with its own processes and cables that can be cut. Several real machines were not tested.

This is a self-test by the authors of the code. Nobody has accepted it independently. Everything is synthetic
simulation with scripted customers. It is no evidence about real customers, and A19 stays open.

## Part A: every moment with every failure, no model

A script that always takes another way after a restart, and does everything again if it has not been given the result. 640 tickets, 296 aimed failures, 25 minutes.

| | `notebook` | `forget` |
|---|---:|---:|
| Aimed failures, all hit | 240 | 48 |
| Taken over by another worker | 192 | 48 |
| … after the effect had been written | 144 | 48 |
| Tickets with a repeated effect | **0** | **48** |
| Tickets that ended wrongly or not at all | **0 of 584** | 48 of 48 |
| Late commands or entries of an old attempt, refused | 24 | 8 |
| Longest wait of another machine | 4.97 s | 0.52 s |

| # | Criterion | Result |
|---|---|---|
| A1 | `notebook`: no repeated effect, all end, all correct, no violation | holds, 584 of 584 tickets |
| A2 | at least 10 of 12 takeovers in each cell | holds, 12 of 12 in all 16 cells |
| A3 | at least 10 old attempts still alive while the new one worked, nothing of theirs got in | holds, 36 alive; 24 late commands or entries, all refused |
| A4 | `forget` repeats on at least 8 tickets | holds, on all 48 |
| A5 | nobody waits longer than 15 s | holds, 4.97 s |
| A6 | both planted faults are caught | holds: without the new time limits (K5) another machine waited 60.1 s, until the harness ended the round; without the look at the lease (K4) 6 late entries got in |

- **The wait is real where it was expected.** If a machine disappears while its transaction is open (M1), all others stand still for about 5 s. That is the store's own limit. In all other moments it was under one second.
- **A cut of 3 s changes nothing.** No ticket was taken over in those 48 rounds.
- **A takeover takes 16 to 19 s,** nearly all of it ComputeMesh's own waiting time.
- **Only 16 of the 144 takeovers after an effect could have shown a repeat.** On the other 128 tickets the shop's own rules refuse a second
  effect, whatever the worker does. All 48 `forget` tickets were chosen so that it was possible. So the fair comparison is 0 of 16 against 48 of 48.
  The plan gave the tickets with that danger to `forget` first; I did not say before the run what that means for the other arm.

## Part B: the same with models

| | `flow` (1.5B, fixed steps) | `free` (4B, chooses every step) |
|---|---:|---:|
| Tickets | 120 | 30 |
| Aimed failures | 54 | 18 |
| Taken over by another machine after an effect | **26** (24 needed) | **15** (9 needed) |
| … on tickets where a second effect was possible | 9 | 15 |
| Tickets with a repeated effect | **0** | **0** |
| Stored answers asked for again | 0 | 0 |
| Late commands or entries of an old attempt, refused | 4 | 1 |
| Ended, or used up its 12 answers | 120 | 30, one of them used up |
| Right at the end, taken over | 25 of 26 | 14 of 15 |
| Right at the end, all others | 66 of 94 | 12 of 15 |
| Longest wait of another machine | 0.66 s | 0.59 s |
| Time | 1 h 33 min | 3 h 3 min |

| # | Criterion | `flow` | `free` |
|---|---|---|---|
| B1 | no repeated effect, no violation, no stored answer asked for again | holds | holds |
| B2 | enough takeovers by another machine after an effect | holds, 26 of 24 needed | holds, 15 of 9 needed |
| B3 | every ticket has ended or used up its answers | holds | holds |

**Do not read the two "right" rows as a comparison.** A ticket is taken over after an effect only if the model had understood it well enough to act, so these are the easier ones.

### What went wrong: M4 does not exist for `flow`

M4 is "the results are stored, the ticket is still open". In `flow` one answer of the model carries out the request, replies and closes the ticket. When the results are stored, the ticket is
already closed. Of the 18 failures aimed at M4:

- 14 waited at the place, all with a closed ticket. In 8 the harness cut the machine off, with nothing left to take over. None of them is among the 26.
- In 6 of these 14 the harness saw the closed ticket first and never told the worker to go on. It waited 11 minutes each time and gave up. These are the "failed jobs" in the
  counts. The tickets were closed before that.
- 4 never had an effect.

All 26 takeovers therefore come from M2 and M3, 36 aimed failures. The step from 36 to 54 aimed tickets, made before the seed existed, gained nothing: with 36, B2
could have been missed by chance in about one run of four. In the trial all three `flow` rounds at M4 had missed because the model had not acted. That is true, but it also means that no
trial had ever reached this moment, and I should have looked.

No round was repeated or left out. The criteria do not ask for a number per moment in part B, so they hold as written.

## Counted twice

The raw files were committed before anything in them was counted. The second program reads only the event logs and the list of rounds: 170 comparisons in part A and 10 in part B, no difference.

## What this changes

- The lab's store now has time limits by default. A machine that disappears blocks the others for about 5 s instead of without end.
- The notebook and the lease stay as they were in B6b. No configuration of record changes, nothing is promoted.
- **Open:** the same on two or more real computers. The harness can do it if the owner names and permits them. And `forget` was not played with models under these failures; B6b did that for a stopped process.
