# ANR-1: files of the run

Records of [`ANR1_REGISTRATION.md`](../../../experiments/neural_recovery/ANR1_REGISTRATION.md); the [results](../../../experiments/neural_recovery/ANR1_RESULTS.md) explain them. Not to be edited.

- `practice_first.json`, `explore_task.txt`: the first practice, and the search for another learning task (amendment 1). `practice.json`, `config.json`, `recorder.json`: the second practice, what it fixed, and check V2.
- `seeds.json`: the hidden seeds and where they come from.
- `raw/SEED.jsonl.gz`: 41 runs of a seed, one a line. `losses` = [steps executed, step of the model, loss on the validation examples], `null` = not a number.
- `names.json` (part 1), `result.json` (part 2), `recount.json` (the second program, all 30 seeds). `null` = not recovered.
- `after_revived_units.txt`: looked at afterwards, not registered.
