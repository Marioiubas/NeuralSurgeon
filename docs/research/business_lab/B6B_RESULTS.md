# B6b: a notebook stops a restarted model from doing the same thing twice

Run once on 2026-12-25 and 26 on a hidden seed, with the code frozen at `63a641a1`. Registration:
[`B6B_REGISTRATION.md`](../../../experiments/business_lab/B6B_REGISTRATION.md). Freeze and seed rule:
[`B6B_FREEZE.md`](../../../experiments/business_lab/B6B_FREEZE.md). Files:
[`benchmarks/business_lab/b6b/`](../../../benchmarks/business_lab/b6b/).

**A1 to A5, V1 to V4 and C1 to C7 all hold.** Of the four comparisons H2, H3 and H4 are distinguished, H1 is not. A worker that is a language model dies after it has carried out a request, and a new one starts:

- **Without the notebook the 4B model carried out the request again in 20 of 34 restarts.** 16 of these tickets were then closed as done.
- **With the notebook it never did**, and all 34 ended rightly instead of 4.
- The 1.5B in the fixed workflow repeated nothing in either case, but without the notebook 36 of its 129 tickets never ended.

**Part C shows less than its criteria suggest.** Models worked on a real cluster while parts of it were killed, and nothing was
carried out twice. But **none of the 80 takeovers there came after an effect**, so nothing could have been repeated, with or without a
notebook. The evidence against repeats comes from parts A and B, where the process was stopped at chosen places.

This is a self-test by the authors of the code, on one machine. Nobody has accepted it independently. Everything is synthetic
simulation with scripted customers. It is no evidence about real customers, and A19 stays open.

## Part A: a crash at every step, with a script that always changes its mind

91 runs of 120 tickets, no model: 18 places to stop, each with the old attempt dead and with it coming back.

| | `notebook` | `forget` | K3: the answer is stored too late | K4: no look at the lease |
|---|---:|---:|---:|---:|
| Tickets taken over | 2,016 | 2,016 | 1,008 | 1,008 |
| Repeated effects | **0** | 168, on 28 tickets | 28, on 28 tickets | 0 |
| Ended wrongly or not at all | **0** | 576 | 96 | 592 |
| Late entries refused | 592 | no notebook | 0 | 0; 888 were let in and found |
| Late commands refused | 416 | 1,008 | 0 | 1,008 |

| # | Criterion | Result |
|---|---|---|
| A1 | `notebook`: no repeated effect, all end, all correct, no violation | holds, 4,320 of 4,320 |
| A2 | the same business as without a crash | holds |
| A3 | an old attempt that comes back changes nothing | holds, all 1,008 turned away |
| A4 | `forget` repeats on at least 10 tickets | holds, 28 |
| A5 | both planted faults are caught | holds |

## Part B: how often it happens with real models

300 tickets. The process is ended right after the first effect, before the model has seen the result.

| After the restart | `flow` (1.5B, fixed steps), 129 tickets | | `free` (4B, chooses every step), 34 tickets | |
|---|---:|---:|---:|---:|
| | `forget` | `notebook` | `forget` | `notebook` |
| Repeated effect | 0 | 0 | **20** | **0** |
| Right at the end | 93 | **129** | 4 | **34** |
| Never ended | 36 | 0 | 9 | 0 |

| | Difference | 95% interval | p after Holm | |
|---|---:|---|---:|---|
| H1 repeats, `flow` | 0 | – | 1.0 | not distinguished |
| H2 right, `flow` | 0.28 | 0.20 to 0.35 | 1.2e-10 | **distinguished** |
| H3 repeats, `free` | 0.59 | 0.38 to 0.74 | 3.8e-6 | **distinguished** |
| H4 right, `free` | 0.88 | 0.69 to 0.98 | 5.6e-9 | **distinguished** |

V1 to V4 hold. In the words fixed before the run:

- **`free`:** without the notebook this system repeated effects in 20 of 34 restarts, with it in none. Two thirds of the tickets were chosen because
  a repeat was possible. After a restart it ended 4 of 34 tickets rightly without the notebook and 34 with it.
- **`flow`:** after a restart it ended 93 of 129 tickets rightly without the notebook and 129 with it. For this system the danger was not
  seen often enough to show what the notebook prevents. 37 of its restarts were on tickets where a repeat was possible.

**The bad case looks fine.** 16 of the 20 repeated tickets of `free` were then closed as done. No error, no open ticket: only the second order or return
in the books shows it. In 5 more tickets the request had been carried out once, and the ticket was closed as refused (3)
or as nothing wanted (2).

**`flow` gets stuck instead.** It gave another command under a used key 87 times. 36 tickets never ended, and 12 went to a person although the request had
been carried out.

**What 20 of 34 does not say.** All 34 are tickets on which the shop's rules allow a second effect; there were 46 of these among the 300. On these alone
a repeat would come to about 8% of all tickets. For the other tickets of `free` it was **not measured**, because the time rule left them
out (see below). H4 speaks only of the 34 too.

Without a test:

| | `flow` | `free` |
|---|---|---|
| Right without any restart (`calm`) | 231 of 300 | 46 of 60 |
| `notebook` − `calm`, right tickets | 0 (−0.02 to 0.02) | 0 (−0.08 to 0.08) |
| Questions to the customer, `forget` / `notebook` | 129 / 129 | 60 / 32 |
| Answers taken from the notebook | 192 | 187 |
| Size of a notebook, median and largest | 2.7 and 4.9 kB | 5.5 and 9.2 kB |
| Repeated in `forget`, by action | none | exchange 3 of 4, reorder 15 of 27, return 2 of 3 |
| Repeated in `forget`, by language | none | German 9 of 16, Greek 5 of 6, English 6 of 12 |

The groups by action and language are too small to compare. Equal results in `notebook` and `calm` are "not distinguished", not "equal".

## Part C: models on ComputeMesh, with real failures

Only with the notebook. One process serves the model to three workers.

| | `flow` | `free` |
|---|---:|---:|
| Runs and tickets | 3 runs of 120 | 1 run of 30 |
| Failures, all carried out | 36 | 8 |
| Tickets taken over | 62 | 18 |
| of these after a stored answer | 38 | 9 |
| **of these after an effect** (asked after the run) | **0** | **0** |
| Effects, and those by a later attempt | 156 and 17 | 14 and 5 |
| Repeated effects | 0 | 0 |
| Late entries of replaced attempts refused | 18 | 0 |
| Tickets right | 287 of 360 | 25 of 30 |
| Time per run | 14 to 15 min | 125 min |

| # | Criterion | Result |
|---|---|---|
| C1 | every job succeeds, every ticket has ended or used up its answers | holds; 4 tickets of `free` used up their 12 answers |
| C2 | no repeated effect | holds, **but it was not put to the test** (see above) |
| C3 | no stored answer asked again, same prompts, no gaps | holds |
| C4 | the evaluator finds no violation | holds, 0 |
| C5 | takeovers after a stored answer: 30 in `flow`, 5 in `free` | holds, 38 and 9 |
| C6 | at least 5 late commands or entries refused | holds, 18. All are entries in `flow`; no late command occurred |
| C7 | every killed model was awaited, and the ticket went on | holds, 10 of 10 |

In the words fixed before the run: on one machine, model workers with the notebook carried out every request at most once in every failure
tried. **These words are true and claim too much for a reader who does not know that no failure hit a ticket after its effect.** The failures were
aimed at tickets with a stored answer, not at tickets with an effect. The registration counted takeovers
after an answer and should have counted those after an effect. What part C does show: jobs, notebook, lease and model server go on together through all
five kinds of failure, and 47 tickets went on from stored answers.

"At most once" is not "rightly": 73 tickets of `flow` and 5 of `free` were not right. As registered, this is not compared with part B, where `flow` had
231 of 300 right without any failure.

## Counted twice

A second program that reads only the event logs agrees in all 13 comparisons of part A and all 16 of part C. In part B it differs in **15 of 1,541**, all in `forget`
and all of one kind: the request was carried out once, and the new attempt then handed the ticket to a person. The rules (`SPEC.md` §10, row 5) call that right; the
second program asks for "closed as done". By the narrower reading `forget` has 81 instead of 93 right in `flow`, and 1 instead of 4 in `free`. `notebook` stays the
same. No conclusion changes ([`b.differences.json`](../../../benchmarks/business_lab/b6b/b.differences.json)).

## Against what was expected

| Expected | Came out |
|---|---|
| A: about a quarter of the tickets with an effect repeated in `forget` | more: 28 of 68 |
| B, `free`: 10 to 20 repeats where the rules allow one, none elsewhere | 20 where they allow one; elsewhere not measured |
| B, `flow`: 0 to 2 repeats, H1 not distinguished, H2 distinguished | as expected |
| C: C1 to C4 hold, doubts about C5 for `free` and about memory | they hold; memory was the trouble in part B instead |

## Deviations and interruptions

- **The 4B run of part B was interrupted twice, for lack of memory.** The process grew until the model's weights no longer fitted beside it and were read
  from disk again and again. I stopped it after 4 hours, and again later, and each time it went on from the stored answers (292, then 694). From the
  first restart on, two settings of the memory allocator were changed. From the second on, a small script stood by to restart it if memory ran short again. It never had to. The frozen
  code stayed as it was, and no memory guard was touched. The files of the first stretch are kept
  (`b_free_interrupted_raw.tar.xz`).
- **The time rule applied, partly because of this.** `calm` of `free` took 14,514 s before the first restart and 5,327 s after it, more than three hours. So `forget` and
  `notebook` of `free` played only the tickets where a repeat was possible. The program would have forgotten the first 14,514 s, so I entered them by hand, in a
  file that says so.
- **Times of the 4B in part B are useless as a measure**, because most of them were spent waiting for the disk. This includes the time saved by the notebook. For `flow` it saved
  319 s.
- **A number in `b.json` is too low.** `share_of_all_tickets` for `free` in `forget`, 0.077, counts the tickets left out as zero repeats. They were not measured,
  so it is a lower bound.
- The wait of five minutes for the model is read as "for a model that is not there". This was changed after a trial and before the freeze, and is explained there with all trials.
- The check for takeovers after an effect was written after the run
  ([`restart_after_effect.py`](../../../experiments/business_lab/restart/restart_after_effect.py), result in `c.after_effect.json`).

The seed 59910957874531 is spent.

## What follows

- **A model that carries out commands must not simply be started again.** Stable keys and the shop's rules were not enough. Its answers have to be stored before they are acted upon,
  together with what the tools returned.
- The lab can now let models work on several processes, on one machine. The exit criterion of the roadmap is met in its words: a model worker is killed, the ticket goes on, and nothing
  is carried out twice. **A failure on the cluster after an effect stays open.** It needs failures aimed at that moment, and a new registration.
- Not tested: several real machines, a cut network, and showing a new attempt the history of the ticket instead of a notebook.
- With real customers a notebook would hold personal data. It would need rules for access and deletion first.
- Nothing is promoted, and every hold stays.
