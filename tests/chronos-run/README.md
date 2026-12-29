# Runs that are killed, held up, or left without disk space

A harness that trains small networks with NeuralSurgeon in real processes, and kills or pauses them at a chosen step, or takes their disk space away. Then it looks at what a user would find: the run directories, the snapshots and the registry of adapters.

The scenarios come from [Chronos](https://github.com/Marioiubas/chronos), a simulator. Its model of NeuralSurgeon's files says what should happen, and this harness says what does. The two exchange files only: neither starts or imports the other. The plan is Chronos's ADR-0073.

It is a test of an implementation on one host. It is no observation of production, and its commits are pinned for research: they accept nothing and release nothing. It changes nothing in `neuralsurgeon/`, and pytest does not collect it.

## Commits

| Commit | Word | What it is |
|---|---|---|
| `6f4e202` | found | `main` of 2026-12-20, in which T1 to T6 were found |
| `de4f368` | repaired | `main` after pull request 12 |
| `1c74c4f` | settled | `main` after pull requests 13 and 14 |
| `afa2700` | kept | `main` after pull request 15: the heartbeat is kept until the run has ended |

## Use

Linux (tried on x86-64), gcc, and Python 3.12 or later with torch, numpy and pyarrow. A CPU is enough.

```sh
tests/chronos-run/build.sh 6f4e202 /tmp/build                    # the pinned source, and gate.c compiled
python tests/chronos-run/harness.py /tmp/build /tmp/runs         # each scenario of that commit once
python tests/chronos-run/harness.py /tmp/build /tmp/runs t3-gap --runs 3
python tests/chronos-run/harness.py /tmp/build /tmp/runs --known # all that is known at this commit; another result is an error
python tests/chronos-run/harness.py /tmp/build /tmp/runs t1-cosine --any-pin    # a scenario that names another commit
python tests/chronos-run/check_harness.py /tmp/build /tmp/check  # the harness itself
```

The exit status is 1 if a run did not happen as its scenario says, if two runs of a scenario had different steps or results, or with `--known` if a result is not the known one. A broken property is a result, and not an error of the harness.

## What it does

| File | What it is |
|---|---|
| `gate.c` | Loaded into each process with `LD_PRELOAD`. A thread that is about to open, write, rename or remove a file below the run's folder asks first, and waits. While the disk is "full", every write there fails with `ENOSPC`. The wall clock is the coordinator's |
| `worker.py` | One command of a scenario: a training script, a resumed one, `neuralsurgeon analyze`, `register`, or a reader of the results. With `sys.monitoring` it also stops where a named function of NeuralSurgeon starts, for the steps that touch no file. It replaces no function |
| `coordinator.py` | Lets one thread go on at a time. One tick is one step of each thread, and steps of the same tick follow the order in which they became due. So a run has the same order each time, and it is one that the operating system could have chosen. It places the faults. A kill is `SIGKILL` |
| `witness.py` | Looks up again, from other evidence, whether each fault struck where the scenario says |
| `checks.py` | Reads what is on the disk after each step, and holds the eight checks against it |
| `harness.py` | Runs scenarios and writes what happened |
| `scenarios/` | 47 scenarios, byte for byte as in Chronos |
| `known.json` | What Chronos's models give for them at each commit: 36, 36, 44 and 43 of the 47. The others name a step that the commit does not have, or a fault that cannot strike there. Two are left out because the model is wrong there: `t18-late-error` and `t18-late-error-later` at `6f4e202`, where closing a run also ends the step that was cut short |

## When a run counts

Only if every fault struck, and struck where the scenario says. The coordinator places a fault by what a thread asks. `witness.py` then compares the scenario with evidence of another kind: the words with which the thread asked, the calls that `gate.c` logged, the files as they lay there at that moment (an empty temporary file before a write, a complete one before a rename), the step that the training loop had reached, the process's exit status, and that nothing came from a killed process afterwards. A fault may not come before its time, nor at a second occasion if there was a first. The disk has to have been full for exactly the writes between the two named steps.

A step ends when it has done all it does. If it is one call on a file, a kill "after" it comes at the next call. That is so too if the disk is full: the write has failed, and its file, with nothing in it, is still to be removed. If it is more than that, such as a line in `events.jsonl` or a step of the optimizer with its heartbeat, the kill comes when the next step begins.

It also has to be true that recording does not change a training: the same training runs once more without NeuralSurgeon, and every step of a training that was not resumed has the same learning rate, the same random state and the same weights, bit for bit.

And a training must not have gone on where its scenario ends it, by `stop` for example.

Otherwise the run is `inconclusive`, with the reason, and none of its results count.

## The checks

| Check | It fails if |
|---|---|
| `n1` | A file cannot be read whole at the moment at which it gets its final name, or the copy of an adapter does not have all of its files then |
| `n2` | A resumed training has another learning rate, random state, batch or weights than the uninterrupted one. Since `1c74c4f` the rate, and with it the weights, may be a call of the scheduler behind if a warning says so, or if the loop was left by `break` within two steps, as NeuralSurgeon's README says. At `afa2700` also after Ctrl-C within `scheduler.step()`, which its README names since then. Until its rate differs, a training has to have the right weights, bit for bit; after that they are not compared. |
| `n3` | A resume does not use the newest complete snapshot, or does not say that it uses an older one |
| `n4` | A run that has ended lacks steps that its `meta.json` does not count |
| `n5` | A run has findings, or has none, from an analysis that did not see all steps, and no `lost_records` finding says so. At `afa2700` one moment is excused, and counted as `partial_findings_excused`: the one that `docs/FORMAT.md` names. The run came to its last heartbeat without having had one for more than 15 seconds, and the analysis had found it like that, or did right after. The time is the one in `control/live.json`. A last heartbeat that found the disk full counts as one. A run that leaves it out is not excused, and neither is one that had it in time and stood still only after it. What was saved may stay only if the one who had to remove it was killed before that: the run what was saved before its end, the analysis what it saved later or left there when it saw the end |
| `n6` | Two trainings record in one directory |
| `n7` | An adapter that was reported as registered is not in the registry, or two have the same name and version |
| `n8` | A registered adapter's files are not there, or are another's |

## The scenarios are known ones

All 47 have a result that Chronos's models gave, and 39 of them had it before this harness existed. The five `n5-slow-run-*` show the moment that `docs/FORMAT.md` names since `afa2700`, and the two `t20-*` what is beside it. `t18-late-error-later` is `t18-late-error` with more steps before the error. CI compares each one with it, so none of what it finds here is a discovery.

| Scenarios | What was known |
|---|---|
| `t1-*`, `t3-*` to `t6-*`, `t13-*`, `t14-*`, `t18-*` | Faults that were reported to NeuralSurgeon, with the numbers of Chronos's reports. Those named `6f4e202` were repaired |
| `n5-*` | An analysis that the end of the run overtakes, and a kill just then. Reported, and repaired at `afa2700` for a run that still says that it goes on |
| `t20-*` | An analysis takes a run for dead that was only busy, and saves when that run has ended. In `t20-run-goes-on` the run has a heartbeat again in between. In `t20-end-stands-still` it had its last one in time and stood still only then. `docs/FORMAT.md` names neither, so `n5` fails |
| `control-*` | No fault, or one that is found: nothing may fail |
| The others | The model's own small cases for one check each |

## What it keeps

Each run has a folder: `observation.json` in the format `chronos-observation/1`, with every exit status and the digests of what ran; `record.json` with the steps in order, the evidence for each fault and every call on a file; `logs/` with the output of each process; and `world/` with the run directories and the registry as they were left. In CI all of it is uploaded, whether the runs were good or not, and kept for 30 days.

## Limits

- One order of the threads for each scenario. Real machines have many.
- Three settings are ones that `inspect()` does not pass on: how long `RunWriter` waits before it writes, how much may wait in its queue, and how often a training looks for commands such as `stop`. The harness sets them on the object: no writing by the clock, in `queue-too-long` room for two batches, and a look before every step. With a tick of a second NeuralSurgeon looks that often by itself.
- `neuralsurgeon analyze` looks at a run's status for itself since `afa2700`. The harness counts those two looks as numbers 4 and 5 of `read-status`, after the three within the analysis.
- A command that fails has the result 1 here, whatever its own exit status is, because the model does not tell them apart. `neuralsurgeon analyze` ends with 2 after an error; that number is among the `exit_statuses` of `observation.json`.
- NeuralSurgeon is Python and has no binary. What the observation calls `binary_sha256` is the digest of a list with one line for each source file: its name, a zero byte and its SHA-256. `archive_sha256` is that of `source.tar`, as `git archive` made it. Both are computed again before each use, and a build whose `source/` has other files in it is refused.
- A tick is a second on the processes' clock, so NeuralSurgeon writes its heartbeat at every step. At `6f4e202` a heartbeat that finds a full disk ends the training with an error. Chronos's model of that commit has no heartbeat. For its three scenarios with a full disk a tick is therefore a millisecond, as short as a training step. Then a training has only its first heartbeat, before its first step. A training that starts while the disk is full ends with that error all the same, and the model does not know it, so such a scenario is not for `6f4e202`. `--tick 1` shows the other case. The later commits do not have this fault, and there a tick is always a second.
- The files that the model does not know (`control/`, `hist/`, `blackbox/`, and `tensors.json` during a training) are written and get no step of their own. `n1` fails if one of them is damaged, and does not count them otherwise. On a full disk they fail too.
- A kill after `make-dir`, at `6f4e202`, does not count: that step may be several calls, and the kill would come after the first one. No scenario asks for it.
- The digest of an adapter's small configuration file is in the cache from the start, because the scenarios speak of the digest of the weights.
- A "full" disk fails each write as a whole. Creating, renaming and removing files still works, and no write is cut in half.
- The wall clock says 2027, and the times of files are the real ones.
- Ctrl-C is a `KeyboardInterrupt` that the scheduler raises at one exact place, and no signal. A scenario that asks for it without a scheduler is refused.
- If a resume is killed while it loads, its choice of a snapshot is judged by the file that it opened or was about to open, and by what it had said by then.
- A power failure is not a kill: what the system had not yet written to the disk is not lost here.
- `judge` follows Chronos's reading of how IntelligenceOS judges a run. It is not IntelligenceOS.
- The training seeds Python's and numpy's random generators as well as torch's. A snapshot holds the state of all three, so without that its length differs from run to run. At `6f4e202`, where two trainings can write one temporary file, a shorter file over a longer one leaves a damaged snapshot: it happened in one of three runs before the seeds were set. `meta.json` still has a measured time in it, so its length can differ too. No known scenario depends on it. If one did, its runs would differ, and the harness says so.
- One device, one process for each training, and no GPU.

It was written by an AI agent (Claude Code), and so was the model.
