# ANR-2: files

Plan: [ANR2_REGISTRATION.md](../../../experiments/neural_recovery/ANR2_REGISTRATION.md). Everything is invented; no real data.

- `healthy.json`: what healthy practice runs look like (seeds 200 to 209). `doctor` compares with it.
- `gate/` (practice, seeds 210 to 309) and `hidden/` ([results](../../../experiments/neural_recovery/ANR2_RESULTS.md)): `raw/<known|new|healthy>/<seed>.jsonl.gz`.

## Format of the raw files

First line, the undisturbed run of the seed: `{"seed", "undisturbed": [[steps executed, step of the model, validation loss], ...], "digests": {step: digest of weights and optimizer}}`.
Every other line is one case:

| Field | |
|---|---|
| `seed`, `kind`, `strength`, `form` | kind of fault (`healthy`: none), `early` or `late` |
| `R` | the step of the decision |
| `of_the_data` | the fault comes again with the same data |
| `digests` | the three held checkpoints: `{step: digest}` |
| `branches` | for each response that was run: `losses` = `[steps executed in all, step of the model, validation loss]` after the response (the R steps before it are included in the first number); `exam` = losses on the examination examples after 20, 40, ... steps |
| `lost` | for each response that was run: lost steps, `null` = not recovered |
| `choices` | for `doctor`, `simple`, `try`: `response`, `tried` (response → steps), `wasted`, `lost`, `notes` |

A loss of `null` was not a finite number. Validation every 20 steps of the model. A response stops when it has recovered.

**Lost steps.** Target = average of the last five losses of the undisturbed run (2,000 steps). A run has recovered at the first measurement for which the average of the last five measurements in a row, all after R executed steps and all finite, is at most the target;
that measurement's executed steps are what it needed. The same rule, applied to the undisturbed run from R on, gives what the undisturbed run needed. `lost` = the first minus the second. A run may execute 4,000 steps in all.

**Choices.** The lost steps of a system are those of its chosen response plus `wasted`: the steps it spent trying responses it did not choose. If the needed steps plus `wasted` exceed 4,000, it has not recovered.
In averages and medians, "not recovered" counts as 4,000 minus what the undisturbed run needed.
