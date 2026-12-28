# CKP-1: files

Plan: [CKP1_REGISTRATION.md](../../../experiments/checkpoint_check/CKP1_REGISTRATION.md). Everything is invented; no real data.

`gate/` (practice) and `hidden/` ([results](../../../experiments/checkpoint_check/CKP1_RESULTS.md)): `seeds.json` (case → seed) and `raw/<kind>-<number>.json.gz`, one case each. Kind `healthy` has no fault. The number modulo 3 is the strength: 0 weak, 1 middle, 2 strong.

| Field | |
|---|---|
| `case`, `kind`, `strength`, `seed` | |
| `settings`, `worlds_drawn` | the world, and how many had to be drawn until one was fit to measure |
| `begin`, `newest_clean` | first step of the fault; the newest checkpoint from before it (healthy: `null` and 1500) |
| `undisturbed` | `[steps executed, step of the model, validation loss]` every 20 steps up to 2,500 |
| `undisturbed_digests`, `digests` | digest of weights and optimizer at each held checkpoint, 600 to 1,500 |
| `branches` | for each checkpoint from `newest_clean` to 1,500: the same three numbers after going on from there with new data. The first number includes the 1,500 steps before |
| `lost` | for each of these checkpoints: lost steps, `null` = not recovered |
| `choices` | for `check`, `newest`, `jump`, `best-loss` (and `jump-4`, only reported): `checkpoint`, `lost`, `notes` |

A loss of `null` was not a finite number. A run stops when it has recovered.

**Lost steps.** Target = average of the last five losses of the undisturbed run. A run has recovered at the first measurement for which the average of the last five measurements in a row, all of this run after the decision and all finite, is at most the target; that measurement's executed steps are what it
needed. The same rule, applied to the undisturbed run after step 1,500, gives what the undisturbed run needed. `lost` = the first minus the second. At most 5,000 steps are executed in all.

**Choices.** A checkpoint from `newest_clean` on costs its `lost`. An older one costs the `lost` of `newest_clean` plus 100 for each checkpoint further back. In averages "not recovered", and everything above it, counts as 5,000 minus what the undisturbed run needed.
