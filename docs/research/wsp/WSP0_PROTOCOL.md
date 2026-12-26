# WSP-0: write and repair small known circuits, with the tasks made by someone else

Date: 2026-12-26. Written before the writer's code and before any task exists.

This is a **self-test of mechanics**: an ordinary program writes and repairs small networks whose whole input domain can be tried. No language
model writes a weight here, nothing is trained, and nothing here says that a model can read or program weights.

The owner's proposal describes an earlier starter (`wsp0_circuit.py`). **Its code and results were not attached, so they were not rerun.** This is a
new implementation from the description. It removes the starter's main weakness, named in the proposal itself: tasks, writer and oracle had one author.

## Who does what

| Role | Who | Sees |
|---|---|---|
| Task author | a separate AI session | only [`TASK_FORMAT.md`](../../../experiments/weight_space/TASK_FORMAT.md), not the writer's code |
| Writer | `circuit/writer.py`, an ordinary program | `tasks.json`; never `truth.json` |
| Scorer | `circuit/score.py`, plain Python without numpy; imports nothing of the writer | the finished weight files, both task files |

The separate session is not a person and shares its model family with the author of the writer. Its independence is limited.

**Order:** format and this page are committed → the tasks are made and only their digests are shown → the writer is tested on tasks of its own →
writer, executor and scorer are committed (the freeze) → the tasks are opened and run **once** → raw output is committed → scored.

## Criteria

| # | Criterion |
|---|---|
| Z1 | *Write:* every requested network is right on all inputs |
| Z2 | *Repair:* every repairable network is right on all inputs afterwards, its protected outputs are **bit-identical** on all inputs, and the change is within the allowed tensors and the allowed number of coefficients |
| Z3 | *No fault:* a network that is already right gets a patch of zero coefficients |
| Z4 | *Refusal:* every impossible or unsupported request is refused with a reason and leaves no candidate. No possible request is refused |
| Z5 | The base file has the same digest afterwards. The stored patch, taken back, gives the base bit for bit |
| Z6 | Another process replays every patch from its stored files and gets the same digest |
| Z7 | *The tasks can tell something:* without a patch every repairable network is wrong on at least one input |
| Z8 | *The scorer can fail:* it reports a wrong coefficient, exchanged truth tables, a changed protected output and a missing network |

**Reported without a criterion:** 200 random patches for each repair, with the same tensor, the same number of coefficients and the same values at
other places; how often they are fully right; time.

If a criterion fails, that is the result. The tasks are then spent; a corrected writer needs new ones.
