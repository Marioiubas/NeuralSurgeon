# Run directory format

A run is a directory of Parquet and JSON files. Other tools can read it directly; `neuralsurgeon.Run` is the reference reader.
[run_format_v1.json](run_format_v1.json) lists the keys, columns and types that every run of format 1 has, and [STABILITY.md](STABILITY.md) says what is promised about them.

```
meta.json            run name, creation time, config, model summary, format_version, loss_kind
tensors.json         [{id, name, kind, module, module_type, order, shape, dtype}]; id is the place in the list
stats/*.parquet      long format: step, tensor, one column per statistic
hist/*.parquet       step, tensor, counts (32 float32); sampled steps only
scalars/*.parquet    step, key, value (loss, lr, user-logged values)
events.jsonl         one JSON object per line (mode problems, uncleared grads, interventions, ...)
findings.json        output of the diagnosis engine; missing if the whole run was not analyzed (see below)
snapshots/step-N.pt  model, optimizer and RNG state at step N
snapshots/state-N.pt scheduler/scaler state (`state=`) for snapshot N, and the optimizers' param group settings
                     (lr, momentum, ...) that the next step used; written one step later. With several optimizers it is always written,
                     and has `iteration` and `grads` (see below)
blackbox/*.pt        the inputs of the step that first went non-finite
```

## Steps and statistics

- `step` counts the steps of the optimizer from 0 (or from `start_step`). `optimizer.step()` ends a step, so a value logged after it carries the number of the next step.
- `stats` has a row per tensor and recorded step, over all micro-batches of the step; not every kind is recorded at every step. Kinds: `act` a module's output, `act_grad` the gradient of it, `grad` a parameter's gradient, `weight` the parameter, `update` its change in this step, `opt` the denominator that an Adam-like optimizer divides its step by.
- `mean`, `std` (not Bessel-corrected), `rms`, `absmax` (largest magnitude), `frac_zero` are over all elements. The first four are NaN when the tensor holds a NaN or an infinity.
- `frac_nonfinite` is the share of elements that are NaN or infinite if `exact_nonfinite` in `meta.json` is true, and otherwise 1 or 0: whether there is any.
- `dead_frac` is the share of units that were never above 0 in the batch (ReLU-like modules), `sat_frac` the share of outputs within 0.01 of a limit (sigmoid, tanh), `update_ratio` the norm of the update over that of the parameter, and `eps_frac` the share of the elements with a gradient so far whose Adam denominator is below 10 times `eps`.
- A statistic that does not apply to a tensor, or was not measured, is NaN.
- `counts` in `hist`: elements by log10 of their magnitude, in 32 equal bins from -12 to 4. The first bin also has the zeros and what is smaller, the last what is larger; NaN and infinities are left out.
- The JSON files are strict JSON: a NaN or infinite number is `null` in them.

## Snapshots with several optimizers

- `optimizer_params` in `step-N.pt` holds the parameter names of each optimizer, so that `load_snapshot` finds the right one in whatever order they are passed.
- `iteration` is in both files; the sidecar has the last word. `after`: the optimizers (by index) that stepped after the first one did. `complete`: whether these are the steps of a whole iteration, as far as was known. `sure`: whether that holds even if the order of the steps varies in this run, which the event `optimizer_order` says. `grads`: whether the iteration ended before the first backward pass after its last step, so that the gradients, the random state and the buffers are those of its end; `null` (None) means yes, unless the event `backward_passes` says that the number of passes varies in this run.
- `grads` in the sidecar holds, per optimizer and parameter index, the gradients that the next backward pass added to. `grads` in `step-N.pt` is used when the sidecar is missing (the run was killed): the gradients of those optimizers that had some left over at the end of the iteration before.
- The event `unlisted_optimizer` names an optimizer that trained the model but was not given to `inspect`; `snapshot_skipped` a snapshot that was due when an exception ended the run within an iteration.
- A snapshot of several optimizers without `iteration` is from an older version: the first optimizer is one step ahead of the others.

## Versioning

`meta.json` carries `format_version` (an integer; runs written before the field existed are version 1). The current version is 1.

- A reader opens every version from 1 up to its own and refuses a newer one with `UnsupportedFormatError`, which says to upgrade.
- Adding a file, statistic, column, scalar, event kind or key does not change the version. Readers fill a statistic column missing from an older run with NaN, and ignore files, columns, keys and event kinds they do not know.
- Removing or renaming a column or key, or changing its type, meaning or units, increases the version.

## Crash safety

A run can be cut off at any point (OOM kill, preemption, Ctrl-C twice):

- Parquet parts, snapshots, the black box, the state sidecar and the JSON files are written to `NAME.<pid>-<random>.tmp` and renamed into place, so a file that exists is complete. Leftover `*.tmp` files of a process that no longer runs can be deleted.
- `events.jsonl` is written line by line. A torn last line is skipped with a warning; a malformed line anywhere else is an error.
- `unfinished` in the state sidecar of the last snapshot: the run ended after `optimizer.step()`, before its loop had changed the objects in `state=`. `missing` has the number of steps by scheduler, where it made as many after every optimizer step before; `unknown` lists the objects of which nothing tells. Without the key there is nothing to say.
- Next to a status `ok` or `error`, `findings.json` is about the whole run. `analyze` does not write it for a run that is going on (`control/live.json` has a heartbeat of the last 15 seconds), a run that ends removes one that is there (and beats once more before, so that it is not taken for a dead one), and an analysis that the end of the run overtakes starts again. If the file is missing, the run was not analyzed (`analyze=False`, a kill, no room), which does not mean that nothing was found. One case is left: a run that had no fresh heartbeat when the analysis looked, because it was busy or held up for longer than that, and that ends before the analysis has saved its findings, even if it has trained on in between. They are removed at once, but stay if the process that would remove them is killed right then. Next to `running` it is about the steps recorded when it was written: usually all steps of a run that was killed, but only a part if the run was just busy for longer than that.
- If the newest snapshot has no state sidecar (the run stopped in between), `load_snapshot(state=...)` warns and uses the newest snapshot that has one.

This covers a process that is killed, not a loss of power: nothing is synced to the disk (`fsync`), so after a power failure or a crash of the operating system, files written shortly before may be missing, empty or damaged. Snapshots carry no checksum, so a bit changed later on the disk is usually not noticed when they are loaded.

## Data that could not be written

Recording never ends a training because the disk is full or too slow. What is lost is in the record instead:

- `dropped_records` in `meta.json` counts the `batches`, `steps` and `bytes` that are not in the run, and the `events` that could not be written. `steps` counts training steps; a batch that failed halfway counts as lost, although some of its Parquet files may exist.
- Each lost batch has a `dropped_records` event with its steps (`first_step` to `step`) and the reason; each snapshot or sidecar that failed has a `snapshot_failed` event.
- `analyze` reports any of these as a `lost_records` finding of severity warning.
- If the last `meta.json` cannot be written, the run keeps the status `running`; it is never `ok`.

Snapshots and black boxes load with `torch.load(weights_only=True)`; see [SECURITY.md](../SECURITY.md).
