# WSP-0: results

Date: 2026-12-26. Protocol: [`WSP0_PROTOCOL.md`](WSP0_PROTOCOL.md). **Six of eight criteria are met; Z2 and Z4 are not.** The writer refused two
repairs that were possible. The tasks are now spent, and the writer was not changed afterwards.

This is a self-test of mechanics. An ordinary program wrote the weights. No language model, no training, no pretrained network was involved, so it is
no evidence that a model can read or program weights.

| # | Criterion | Result | |
|---|---|---|---|
| Z1 | requested networks are right on all inputs | 16 of 16 | met |
| Z2 | repairs are right, protected outputs bit-identical, within the limits | **25 of 27** | **not met** |
| Z3 | right networks are left alone | 6 of 6 | met |
| Z4 | impossible and unsupported requests are refused, possible ones are not | 15 of 15 refused, but **2 possible ones refused too** | **not met** |
| Z5 | base unchanged, and it comes back bit for bit | 47 of 47 | met |
| Z6 | another process replays every patch to the same digest | 47 of 47 | met |
| Z7 | every repairable network was wrong before | 27 of 27 | met |
| Z8 | the scorer reports planted faults | 25 of 25 for each of three faults, and the missing network | met |

All 64 tasks took 17 seconds, the slowest 4.9.

## The two failures

Both need two changes that only work together, and the writer changes at most one hidden unit at a time.

| Task | Fault | The author's repair |
|---|---|---|
| t012 | the threshold is one too high in **two** hidden units | two numbers in `b1` |
| t052 | one hidden unit misses a condition, and another is not read | one number in `W1`, one in `W2` |

In both cases the writer answered *not-found*: "this program knows no patch; that is no proof that there is none". It never called a possible repair
impossible. Of the 8 impossible requests it proved 4 impossible and answered *not-found* to the other 4.

## Random patches are a weak control here

For each of the 25 repairs, 200 random patches put the same differences at other places of the same tensors, for `W2` and `b2` in the row of the
same output. **547 of 5,000 (11%) were fully right**, and 20 of the 25 repairs had at least one such lucky patch.

| Numbers changed | Repairs | Random patches fully right |
|---|---|---|
| 1 | 10 | 417 of 2,000 |
| 2 | 10 | 120 of 2,000 |
| 3 | 4 | 9 of 800 |
| 4 | 1 | 1 of 200 |

The reason is simple: these patches are told the tensor, the output, the number and the exact size of the changes, and only have to hit the place in a
small network. In one task (t054) there is only one such place, so all 200 are the repair itself. **A random patch of this kind therefore says
little about skill in small networks.** In WSP-1 to WSP-3 chance has to be stated for each task, and a control has to lack the size too.

## How far this can be trusted

- **Tasks:** made by a separate AI session that saw only the format. Digests were committed with the frozen code (`64801ce`), the raw output before
  scoring (`24057b4`). That session is not a person and is of the same model family.
- **Scorer:** shares no code with the writer, but has the same author. So all 47 networks were run again with the task author's evaluator: **0 differences**
  ([`wsp0_recheck.json`](../../../benchmarks/weight_space/wsp0_recheck.json)). It also confirms that both refused tasks were possible.
- **The starter in the owner's proposal was not rerun**, because its code and results were not attached.
- Small networks only: at most 8 inputs, 32 hidden units, two layers, functions with values 0 and 1.

## Files

The protocol calls the programs `writer.py` and `score.py`; they are `wsp_writer.py` and `wsp_score.py`, so that no other module has the same name.

[`benchmarks/weight_space/`](../../../benchmarks/weight_space): tasks, truth, digests, raw output (`wsp0_raw.tar.xz`), score, recheck, and the author's
generator, checker and known repairs (`wsp0_author.tar.xz`).

```bash
python experiments/weight_space/circuit/wsp_run.py benchmarks/weight_space/wsp0_tasks.json OUT
```

```bash
python experiments/weight_space/circuit/wsp_score.py benchmarks/weight_space/wsp0_tasks.json benchmarks/weight_space/wsp0_truth.json OUT
```
