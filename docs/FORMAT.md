# Run directory format

A run is a directory of Parquet and JSON files. Other tools can read it directly; `neuralsurgeon.Run` is the reference reader.

```
meta.json            run name, creation time, config, model summary, format_version, loss_kind
tensors.json         [{id, name, kind, module, module_type, order, shape}]
stats/*.parquet      long format: step, tensor, one column per statistic
hist/*.parquet       step, tensor, counts (list<float32>); sampled steps only
scalars/*.parquet    step, key, value (loss, lr, user-logged values)
events.jsonl         one JSON object per line (mode problems, uncleared grads, interventions, ...)
findings.json        output of the diagnosis engine
snapshots/step-N.pt  model, optimizer and RNG state at step N
snapshots/state-N.pt scheduler/scaler state (`state=`) for snapshot N, written one step later
blackbox/*.pt        the inputs of the step that first went non-finite
```

## Versioning

`meta.json` carries `format_version` (an integer; runs written before the field existed are version 1). The current version is 1.

- A reader opens every version from 1 up to its own and refuses a newer one with `UnsupportedFormatError`, which says to upgrade.
- Adding a statistic, scalar, event kind or meta key does not change the version. Readers fill a statistic column missing from an older run with NaN, and ignore keys and event kinds they do not know.
- Removing or renaming a column, or changing a column's meaning or units, increases the version.

## Crash safety

A run can be cut off at any point (OOM kill, preemption, Ctrl-C twice):

- Parquet parts, snapshots, the black box, the state sidecar and `findings.json` are written to `NAME.tmp` and renamed into place, so a file that exists is complete. Leftover `*.tmp` files can be deleted.
- `events.jsonl` is line-buffered. A torn last line is skipped with a warning; a malformed line anywhere else is an error.
- If the newest snapshot has no state sidecar (the run stopped in between), `load_snapshot(state=...)` warns and uses the newest snapshot that has one.

Snapshots and black boxes load with `torch.load(weights_only=True)`; see [SECURITY.md](../SECURITY.md).
