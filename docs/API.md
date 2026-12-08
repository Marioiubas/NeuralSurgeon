# API reference

Generated from the code by `tools/gen_api.py`; edit the docstrings, not this file.
A test fails when this file is out of date.

Sections marked *experimental* work and are tested, but their interface may change before 1.0.
Live surgery (`neuralsurgeon.surgery`) and DDP recording (`neuralsurgeon.distributed`) are experimental too.

## Recording

### `ns.inspect`

```python
ns.inspect(model: 'nn.Module', optimizer: 'torch.optim.Optimizer | Iterable[torch.optim.Optimizer] | None' = None, **kwargs: 'Any') -> 'Iterator[Session]'
```

Record a training (or inference) run of ``model``.

Example::

    from neuralsurgeon import inspect

    with inspect(model, optimizer=opt):
        train(model, dataset)

Steps are detected from ``optimizer.step()``. Without an optimizer
argument, any optimizer that owns the model's parameters is picked up.
For loops with no optimizer, call ``session.step()`` yourself.

### `class ns.Session`

```python
ns.Session(model: 'nn.Module', optimizer: 'torch.optim.Optimizer | Iterable[torch.optim.Optimizer] | None' = None, *, run: 'str | None' = None, runs_dir: 'str | os.PathLike | None' = None, profile: 'str' = 'standard', stats_every: 'int | None' = None, capture: 'Iterable[str] | None' = None, hist_every: 'int | None' = None, weight_every: 'int | None' = None, update_every: 'int | None' = None, flush_every: 'int' = 200, max_steps: 'int | None' = None, start_step: 'int' = 0, meta: 'dict | None' = None, halt_on_nonfinite: 'bool' = False, exact_nonfinite: 'bool | None' = None, analyze: 'bool' = True, verbose: 'bool' = True, config: 'dict | None' = None, blackbox_steps: 'int' = 4, snapshot_every: 'int | None' = None, keep_snapshots: 'int' = 3, control: 'bool' = True, stop_raises: 'bool' = True, state: 'dict | None' = None, expect: 'Iterable[str]' = (), memory_every: 'int | None' = None)
```

Instruments one model (and its optimizer) and records a run.

Use :func:`neuralsurgeon.inspect` rather than constructing this directly.

#### `.start() -> 'Session'`

Install hooks and begin recording. Returns self; `with` calls this for you.

#### `.close(exc: 'BaseException | None' = None) -> 'None'`

Remove hooks, flush data, write meta.json and run the analysis.

Idempotent. `exc` records why training stopped, if it crashed.

#### `.add_state(**state: 'Any') -> 'None'`

Register more stateful objects (``state_dict()`` / ``load_state_dict()``),
as ``state=`` does: saved with snapshots, and an AMP ``GradScaler`` is
tracked (loss scale, skipped steps, the unscaled loss). For objects
created after the session started.

#### `.log(**values: 'float | torch.Tensor') -> 'None'`

Log scalar values (loss, accuracy, ...) for the current step.

#### `.step() -> 'None'`

End a step manually (inference, or loops without an optimizer).

#### `.set_cadence(**every: 'int') -> 'dict[str, int]'`

Change how often each kind of data is recorded (``stats_every``,
``hist_every``, ``weight_every``, ``update_every``) from the next step
on. Returns the previous values, for `restore_cadence`.

#### `.restore_cadence(saved: 'dict[str, int]') -> 'None'`

Put back the values `set_cadence` returned.

#### `.emit_event(step: 'int | None', type_: 'str', **data: 'Any') -> 'None'`

Add an event to the run's timeline (``events.jsonl``); a no-op
before `start` or after `close`. ``step`` defaults to the current step.

#### `.flush() -> 'None'`

Hand everything recorded so far to the writer thread.

#### `.log_labels(labels: 'torch.Tensor', input_ids: 'torch.Tensor | None' = None, ignore_index: 'int' = -100) -> 'None'`

Record statistics of this step's target labels (on recording steps).

Called automatically when the model's forward gets ``labels=`` (the
Hugging Face convention, with ``input_ids=`` when present); call it
yourself in loops that pass targets to the loss instead. Recorded:
the share of labels equal to ``ignore_index``, the share and value of
the most common other label, and how often labels equal ``input_ids``
at the same position. No host synchronization.

#### `.save_snapshot(step: 'int | None' = None) -> 'Path'`

Save model + optimizer + RNG state, for resuming or replaying from here.

### `ns.log`

```python
ns.log(**values: 'float | torch.Tensor') -> 'None'
```

Log scalars into the active session (no-op when none is active).

### `ns.step`

```python
ns.step() -> 'None'
```

End a step of the active session manually.

### `ns.current`

```python
ns.current() -> 'Session | None'
```

The innermost open session (this thread's first, then any), or None.

### `class ns.NonFiniteError`

Raised when halt_on_nonfinite=True and a NaN/Inf appears.

### `class ns.StopTraining`

Raised at a step boundary after a ``stop`` command; ``inspect()`` swallows it.

## Reading runs

### `ns.open`

```python
ns.open(path: str) -> neuralsurgeon.store.Run
```

Open a recorded run for querying.

### `class ns.Run`

```python
ns.Run(path: 'str | os.PathLike')
```

Read-only view of a run directory. Loads everything into numpy.

Stat rows are kept sorted by (tensor, step), with an offset per tensor, so
`series()` is a slice and does not scan the whole table.

#### `.tensor(name_or_id: 'str | int', kind: 'str | None' = None) -> 'TensorInfo'`

Look up a tensor by id or name.

A name can have several kinds (grad, weight, update, opt, act, act_grad);
pass `kind` to choose one, otherwise the first available kind is used.
Raises KeyError if nothing matches.

#### `.tensors_of_kind(kind: 'str') -> 'list[TensorInfo]'`

All tensors of one kind, in model order.

#### `.series(tensor: 'str | int', stat: 'str', kind: 'str | None' = None) -> 'tuple[np.ndarray, np.ndarray]'`

`(steps, values)` of one statistic for one tensor, sorted by step.

`stat` is a name from `STAT_NAMES`, e.g. "rms" or "absmax".

#### `.matrix(kind: 'str', stat: 'str') -> 'tuple[list[TensorInfo], np.ndarray, np.ndarray]'`

(tensors, steps, values[tensor, step]) with NaN where not recorded.

#### `.scalar(key: 'str') -> 'tuple[np.ndarray, np.ndarray]'`

`(steps, values)` of a logged scalar such as "loss" or "lr"; empty arrays if never logged.

#### `.hist(tensor: 'str | int', step: 'int | None' = None, kind: 'str | None' = None) -> 'dict'`

Log-magnitude histograms of a tensor: `{"edges", "steps", "counts"}`.

With `step`, only the last histogram recorded at or before that step is returned.

#### `.amp_skipped_steps() -> 'np.ndarray'`

Steps a GradScaler skipped because it found inf/NaN gradients.

#### `.nonfinite_rows() -> 'np.ndarray'`

Boolean mask of stat rows with NaN/Inf values that point to a problem.

Gradients on steps a GradScaler skipped are left out: finding inf/NaN in
scaled gradients and skipping the step is how loss scaling works.

#### `.first_nonfinite_step() -> 'int | None'`

First step with a NaN/Inf in any tensor or in the loss (see `nonfinite_rows`).

#### `.until(step: 'int') -> 'Run'`

A copy holding only steps before `step` (used to ignore the
aftermath of a NaN when diagnosing other problems).

#### `.label(tensor: 'str | int') -> 'str'`

Display label: the tensor name, with its module type when known.

#### `.snapshots() -> 'list[int]'`

Steps that have a saved snapshot, ascending.

#### `.snapshot_path(step: 'int | None' = None) -> 'Path'`

File of the snapshot at `step` (latest at or before it; latest overall if None).

#### `.load_snapshot(step: 'int | None' = None, model=None, optimizers=None, restore_rng: 'bool' = True, state: 'dict | None' = None, trust: 'bool' = False) -> 'dict'`

Load the snapshot at `step` (or the latest one at or before it) into
`model` / `optimizers` / the objects in `state` (schedulers, AMP
scalers, anything with ``load_state_dict``). Returns the raw snapshot.

Snapshots load with ``torch.load(weights_only=True)``; ``trust=True``
allows full unpickling, for snapshots written by older versions.

#### `.blackbox(trust: 'bool' = False) -> 'dict | None'`

The inputs saved when the run first went non-finite, if any.

#### `.findings() -> 'list[dict]'`

Findings saved by the last `analyze` (findings.json); empty if none.

#### `.name` (property)

Run name from meta.json, else the directory name.

#### `.num_steps` (property)

Number of recorded steps (last recorded step + 1).

### `ns.list_runs`

```python
ns.list_runs(root: 'str | os.PathLike') -> 'list[Path]'
```

Run directories under `root` (or `root` itself if it is a run), newest first.

Includes ranks of distributed runs and replays.

## Diagnosis

### `ns.analyze`

```python
ns.analyze(path: 'str | Path | Run', write: 'bool' = True) -> 'list[dict]'
```

Run every detector over a recorded run and return its findings, most severe first.

`path` is a run directory or an already opened `Run` (which is not
modified). With `write`, the findings are also saved to the run's
findings.json.

### `ns.detector`

```python
ns.detector(fn: 'DetectorFn | None' = None, *, name: 'str | None' = None, severity: 'str' = 'warning')
```

Register a detector. It receives a :class:`Run` and returns findings.

It may return a Finding, a list of them, None, or a string (the title of
a finding with the given severity)::

    @neuralsurgeon.detector(severity="warning")
    def residual_growth(run):
        steps, rms = run.series("blocks.11", "rms")
        if rms[-1] > 10 * rms[0]:
            return "Residual stream RMS grew more than 10x"

### `class ns.Finding`

Fields: `detector, severity, title, summary, step, location, layers, evidence, causes, fixes, confidence, kind, stat, actions`

Finding(detector: 'str', severity: 'str', title: 'str', summary: 'str' = '', step: 'int | None' = None, location: 'str | None' = None, layers: 'list[str]' = <factory>, evidence: 'dict[str, Any]' = <factory>, causes: 'list[str]' = <factory>, fixes: 'list[str]' = <factory>, confidence: 'str' = 'high', kind: 'str | None' = None, stat: 'str | None' = None, actions: 'list[dict]' = <factory>)

#### `.to_dict() -> 'dict'`

JSON-ready dict, with a stable `id` built from detector, location and step.

## Time travel

### `class ns.Replay`

```python
ns.Replay(run: 'str | Path | Run', model: 'nn.Module', optimizers: 'torch.optim.Optimizer | Iterable[torch.optim.Optimizer]', train_step: 'TrainStep', batch_at: 'Callable[[int], Any]', *, state: 'dict | None' = None, trust: 'bool' = False)
```

Re-run a recorded training run from its snapshots.

`model` and `optimizers` are fresh instances of the ones recorded;
`train_step(model, optimizer, batch)` performs one optimizer step, and
`batch_at(step)` returns the batch that step used. Snapshots are loaded
with PyTorch's weights-only loader unless `trust=True`.

#### `.restore(before: 'int') -> 'int'`

Load the latest snapshot taken before step `before`; return its step.

#### `.run_steps(start: 'int', stop: 'int', *, changes: 'dict | Callable | None' = None, record: 'bool' = True, name: 'str | None' = None, is_bad: 'BadFn | None' = None, stop_when_bad: 'bool' = True, **inspect_kwargs) -> 'ReplayResult'`

Replay steps start..stop (inclusive). Steps between the snapshot and
`start` are fast-forwarded without recording. Surgery done during the
original run is applied again at the same steps.

#### `.run(start: 'int', stop: 'int', *, changes: 'dict | Callable | None' = None, record: 'bool' = True, name: 'str | None' = None, is_bad: 'BadFn | None' = None, stop_when_bad: 'bool' = True, **inspect_kwargs) -> 'ReplayResult'`

Replay steps start..stop (inclusive). Steps between the snapshot and
`start` are fast-forwarded without recording. Surgery done during the
original run is applied again at the same steps.

#### `.bisect(is_bad: 'BadFn' = default_is_bad, *, until: 'int | None' = None, record: 'bool' = True, strategy: 'str' = 'binary', precheck: 'bool' = True) -> 'BisectResult'`

Find the first step after which `is_bad(model, optimizer, loss)` holds.

Snapshots are checked with ``loss=None`` (by binary search, or one by
one with ``strategy="linear"``); then the steps after the last good
snapshot are replayed one at a time, and the replay of the bad step is
recorded in full detail.

Binary search assumes that once the state is bad it stays bad (true for
NaN/Inf weights). The result says whether that held for the last
snapshot (``monotone``) and whether the failure reproduced at all
(``reproduced``): nondeterministic kernels or a ``batch_at`` that does
not return the original batches can make it vanish on replay. A
predicate that returns None for ``loss=None`` (it needs a loss to
decide) makes bisect replay from the earliest snapshot instead.

Before replaying, bisect replays the first step after the last good
snapshot and compares its loss with the recording (``precheck``);
if they differ by more than 0.1%, ``batch_at`` or ``train_step`` does
not reproduce the run, and it raises `ReplayMismatchError` rather
than search with the wrong data.

#### `.verify(start: 'int', stop: 'int', *, rtol: 'float' = 0.0, atol: 'float' = 0.0) -> 'VerifyResult'`

Replay steps start..stop without changes and compare the losses with
the recorded ones: ``exact`` (bit-identical), ``within_tolerance``
(|a-b| <= atol + rtol*|b| everywhere) or ``diverged``.

### `class ns.VerifyResult`

Fields: `status, start, stop, compared, first_mismatch, max_abs_diff, recorded, replayed`

How a replay compares with the recorded run.

### `class ns.BisectResult`

Fields: `step, last_good_snapshot, snapshots_checked, steps_replayed, first_bad_snapshot, interval, reproduced, monotone, notes`

BisectResult(step: 'int | None', last_good_snapshot: 'int | None', snapshots_checked: 'int', steps_replayed: 'int', first_bad_snapshot: 'int | None' = None, interval: 'tuple[int, int] | None' = None, reproduced: 'bool' = False, monotone: 'bool | None' = None, notes: 'list[str]' = <factory>)

## Experiments (experimental)

### `ns.experiment`

```python
ns.experiment(replay: 'Replay', arms: 'dict[str, dict | Callable]', *, start: 'int', horizon: 'int', seeds: 'list[int | None] | None' = None, eval_fn: 'Callable[[torch.nn.Module], float] | None' = None, metric: 'str | None' = None, control: 'bool' = True, record: 'bool' = False, is_bad=default_is_bad) -> 'ExperimentResult'
```

Run each arm (and an unchanged control) for `horizon` steps from `start`.

arms:    name -> changes, as ``Replay.run(changes=...)`` takes them
         ({"lr": ..., "lr_scale": ..., "clip_grad_norm": ..., "weight_decay": ...,
         "freeze": [...], "fn": callable}) or a callable(model, optimizer).
seeds:   reseed the RNGs at `start` with each seed (None keeps the snapshot's RNG).
eval_fn: model -> float (lower is better), called after each arm, e.g. validation loss.
metric:  "eval" (default when eval_fn is given), "tail" (default otherwise: mean
         training loss over the last 10% of steps), "final" or "mean".
record:  record every arm as a replay run (under <run>/replays) for the UI.

### `class ns.ExperimentResult`

Fields: `start, horizon, seeds, metric, arms, notes`

ExperimentResult(start: 'int', horizon: 'int', seeds: 'list', metric: 'str', arms: 'dict[str, ArmSummary]', notes: 'list[str]' = <factory>)

#### `.delta(arm: 'str') -> 'dict'`

Paired comparison of `arm` with the control, seed by seed.

``mean``: mean difference of the metric where both are finite (negative:
the arm is lower). ``better_in``: seeds where the arm is lower, or where
the control diverged and the arm did not; ``worse_in`` the reverse.

#### `.best() -> 'str'`

The arm with the lowest mean metric among arms that never diverged.

#### `.table() -> 'str'`

Text table comparing every variant with the baseline.

#### `.to_dict() -> 'dict'`

JSON-ready dict of the experiment and its results.

## Checkpoint diff

### `ns.diff`

```python
ns.diff(a: 'Any', b: 'Any', *, model: 'nn.Module | None' = None, probe: 'Iterable | None' = None, max_examples: 'int' = 1024, spectral: 'bool' = True, device: 'str | torch.device' = 'cpu', trust: 'bool' = False) -> 'DiffReport'
```

Compare two checkpoints. See the module docstring.

Files load with ``torch.load(weights_only=True)``; pass ``trust=True`` only
for checkpoints from a trusted source that need full unpickling.

### `class ns.DiffReport`

Fields: `a, b, params, layers, behaviour, missing_in_b, missing_in_a`

DiffReport(a: 'str', b: 'str', params: 'list[ParamDiff]' = <factory>, layers: 'list[LayerDiff]' = <factory>, behaviour: 'dict[str, Any]' = <factory>, missing_in_b: 'list[str]' = <factory>, missing_in_a: 'list[str]' = <factory>)

#### `.to_dict() -> 'dict'`

JSON-ready dict (non-finite numbers become None).

#### `.save(path: 'str | Path') -> 'Path'`

Write the report as JSON to `path` and return it.

#### `.most_changed(n: 'int' = 10) -> 'list[ParamDiff]'`

The `n` parameters with the largest relative change.

#### `.summary(top: 'int' = 10) -> 'str'`

Human-readable text report listing the `top` most-changed parameters.

## Memory (experimental)

### `ns.memory.report`

```python
ns.memory.report(run: 'str | Path | Run', batch_sizes=(), budget: 'str | int | None' = None) -> 'dict'
```

Latest memory measurement of a run, and a forecast for other batch sizes.

### `ns.memory.format_report`

```python
ns.memory.format_report(rep: 'dict') -> 'str'
```

### `ns.memory.parse_bytes`

```python
ns.memory.parse_bytes(s: 'str | int | float') -> 'int'
```

## Fine-tuning: base models, datasets, LoRA

### `ns.tune.load_base`

```python
ns.tune.load_base(source: 'str | Path', *, task: 'str' = 'causal-lm', revision: 'str | None' = None, dtype: 'Any' = 'auto', device: 'Any' = None, num_labels: 'int | None' = None, trust_remote_code: 'bool' = False, register: 'bool' = True, registry: 'Registry | None' = None) -> 'BaseModel'
```

Import a model and its tokenizer from the Hugging Face hub or a local directory.

``task`` is ``"causal-lm"`` (text generation) or ``"seq-cls"`` (text
classification; pass ``num_labels``). ``revision`` pins a hub branch, tag
or commit. ``dtype`` is ``"auto"`` (the checkpoint's own), a torch dtype,
or a name such as ``"bf16"``. ``device`` moves the model after loading.

If the tokenizer has no padding token, the end-of-sequence token is used
and ``info.pad_token_added`` is True. With ``register`` (default) the
record is saved to the local registry. ``trust_remote_code`` runs Python
code shipped with the model; leave it off unless you trust the source.

### `class ns.tune.BaseModel`

Fields: `model, tokenizer, info`

A loaded base model, its tokenizer and its record.

### `class ns.tune.BaseModelInfo`

Fields: `id, source, origin, task, revision, content_hash, pinned, architecture, model_type, n_params, dtype, vocab_size, tokenizer_hash, pad_token_added, created_at`

What was imported, from where, at which exact revision.

``id`` is ``"bm_"`` plus 16 hex digits. For a hub model it is derived from
the name and the resolved commit; for a local directory, from the bytes of
its model files. ``revision`` is None when the hub commit could not be
resolved, in which case the ID is not reproducible and ``pinned`` is False.

### `ns.tune.tokenizer_hash`

```python
ns.tune.tokenizer_hash(tokenizer: 'Any') -> 'str'
```

A stable fingerprint of a tokenizer: vocabulary, merges, normalizer,
special tokens and chat template. Two tokenizers with the same hash
produce the same token IDs.

### `ns.tune.dataset`

```python
ns.tune.dataset(source: 'str | Path | Iterable[dict] | Any', *, split: 'str | None' = None, revision: 'str | None' = None, tokenizer: 'Any' = None, register: 'bool' = True, registry: 'Registry | None' = None) -> 'DatasetVersion'
```

Version a dataset: hash every row and record schema, row count and a preview.

``source`` is a ``.jsonl``/``.ndjson``, ``.json`` (a list of objects),
``.csv`` or ``.tsv`` file; a list of dicts; a Hugging Face
``datasets.Dataset``; or a Hugging Face hub dataset name (needs the
``finetune`` extra; ``split`` defaults to ``"train"``).

``tokenizer`` (optional) records which tokenizer the data is meant for,
as ``tokenizer_hash``; it does not change the version ID. With
``register`` (default), the version is saved to the local registry
(``registry`` or ``$NEURALSURGEON_HOME``).

### `class ns.tune.DatasetVersion`

Fields: `id, content_hash, rows, schema, preview, source, format, split, revision, tokenizer_hash, created_at, _rows, _hf`

One immutable version of a dataset.

``id`` is ``"ds_"`` plus the first 16 hex digits of ``content_hash``.
Use ``iter_rows()`` to read the data back; it raises
``DatasetChangedError`` if the source no longer matches this version.

#### `.iter_rows(verify: 'bool' = True) -> 'Iterator[dict]'`

Yield the rows. With ``verify`` (default), hash them on the way and
raise ``DatasetChangedError`` at the end if they differ from this version.

#### `.verify() -> 'bool'`

True if the source still holds exactly this version's rows.

### `ns.tune.load_dataset_version`

```python
ns.tune.load_dataset_version(id: 'str', registry: 'Registry | None' = None) -> 'DatasetVersion'
```

Look up a recorded dataset version by ID.

### `class ns.tune.Registry`

```python
ns.tune.Registry(root: 'str | Path | None' = None)
```

Content-addressed records of base models and dataset versions.

``Registry()`` uses the default home; pass ``root`` (the home directory)
to keep a project-local registry.

#### `.put(kind: 'str', record: 'dict') -> 'dict'`

Store ``record`` under ``record['id']`` unless it is already there.

Returns the stored record (the earlier one when it already existed).

#### `.get(kind: 'str', id: 'str') -> 'dict | None'`

The record with this ID, or None.

#### `.list(kind: 'str') -> 'list[dict]'`

Every record of one kind, oldest first.

#### `.file_hash(path: 'str | Path') -> 'str'`

SHA-256 of a file's bytes, cached by (path, size, mtime).

Model weights can be gigabytes; the cache makes re-loading the same
local model cheap. A changed file has a new size or mtime and is
hashed again.
