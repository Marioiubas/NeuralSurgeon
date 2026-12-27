# Changelog

Unreleased work is listed under the next version. Dates are when work landed on `main`.

## Unreleased

### Licensing and publishing
- NeuralSurgeon is licensed under Apache-2.0 (`LICENSE`, declared in the package metadata).
- `release.yml` publishes with PyPI trusted publishing: a pre-release tag (`a`, `b`, `rc`) uploads to TestPyPI, a final tag to PyPI, and the GitHub Release is created only after the upload succeeds. `tools/release_check.py` also requires `LICENSE`. README links are absolute, so they work on the PyPI page (a test enforces it).
- `benchmarks/gpu_suite.py` and `docs/GPU_BENCHMARK.md`: a GPU benchmark anyone with an NVIDIA card can run and send back.

### Security
- Checkpoints, snapshots and black boxes load with `torch.load(weights_only=True)`. Files that need more raise `UntrustedFileError`; opt in with `trust=True` / `--trust`.
- The UI server requires a token (printed URL, cookie, `Authorization: Token …` header). `--token`, `$NEURALSURGEON_TOKEN` and `--no-token` control it. See [SECURITY.md](SECURITY.md).

### Fixed
- `ns.tune.memcheck`: the pre-load memory check now reads parameter counts from the local Hugging Face cache when the Hub is unreachable (offline runs previously skipped the check and recorded `checked: false`).
- `personalize.codeproof.check_decision`: an intact BLOCK decision record (CodeProof exit code 1) now verifies; only exit code 2 means the record does not verify.

- Resuming or replaying from a snapshot with a learning-rate scheduler (`state=`) is exact. The snapshot holds the rates from before `scheduler.step()`, so training went on with a wrong learning rate (and momentum, for `OneCycleLR`), for one step or to the end of the run. The state sidecar now keeps the param group settings. For older snapshots the rate is put back from the scheduler's state, with a warning where that is not enough.
- `Replay` with both a scheduler and an `lr` intervention: the intervention rescales the scheduler as it did in the run; before, the replay diverged at the next scheduler step.
- `Replay.verify` returns `no_reference`, not `exact`, when it compared nothing. `bisect` adds a note when its first check compared nothing.
- Data that could not be written (disk full, or the queue full) is counted in `dropped_records`, also for the last batch, and a run with gaps gets a `lost_records` warning (new detector, zoo case `disk_full`). A full disk no longer ends the training through an event, a snapshot or the final metadata; a snapshot that failed leaves a `snapshot_failed` event.
- Two processes that start a run of the same name at the same moment get different directories: creating the directory claims the name. The same for the group directory of a distributed run.
- Two processes that register adapters at the same moment no longer fail on a shared temporary file, and get different versions of the name: the registry is locked across processes.

### Added
- Personalization Campaign III (experimental research, not a product feature): pre-registered protocol and results for activation patching, activation steering, weight editing (ROME, MEMIT, gated memory) and a fair comparison against prompting, retrieval and LoRA on Qwen2.5-0.5B, with a Qwen2.5-1.5B replication. See `docs/research/CAMPAIGN_III_RESULTS.md`; raw results in `benchmarks/open_models/personalization/2026-12-17-campaign3/`.
- MCP: `run_overview` serves the run's training settings (`config`) and fine-tuning metadata (`tune`), so an agent can compare what it sees with what was configured. `--policy` works without `--allow-surgery`: proposals are checked against it (`policy_allows`, `surgery_enabled` in each proposal).
- `lr_jump` detector: the learning rate held steady for 5 steps, then rose 5x or more in one step, with no `lr` surgery to explain it. Zoo case `lr_schedule_jump` (passes on 3 seeds under every profile; no healthy control triggers it). Found in the NeuroSurgery experiments, where a 50x schedule fault produced a loss spike too small for `loss_dynamics` (robust z 4.2 against noisy batch-4 losses) but cut held-out exact match from 21% to 1%.
- Supervised surgery over MCP. `neuralsurgeon mcp --allow-surgery --policy FILE` enforces a policy (allowed operations, argument ranges, parameter globs, a cap on changes per run, a required reason); refused calls change nothing. Proposals, changes and refusals are journaled to `<run>/agent_journal.jsonl` with the agent's reason and evidence. New tools `propose_intervention` (also on a read-only server), `get_journal` and `get_policy`; `surgery` takes `reason` and `evidence`.
- Watch mode, `inspect(..., watch={...})` and `tune.lora(watch=...)`: runs the detectors on the live run every N steps and, when a new finding at or above `severity` appears, holds training at the step boundary for review until `resume` or a timeout (`on_timeout` continue or stop). Findings are logged as `watch_finding` events and shown in `live_status`.
- Apple Silicon (MPS) measurements: recorder overhead (MLP and transformer) and LoRA runs on GPT-2, distilgpt2 and Qwen2.5-0.5B, in docs/BENCHMARKS.md, with `benchmarks/lora_mps.py`. On MPS the memory estimate now adds a Metal allocator-cache term (the larger of 1.25 GiB and half of weights plus estimate), since the driver's total ran 0.5–1.3 GiB above live tensors.
- `tests/test_mps.py`: recorded loop and LoRA run on MPS, skipped where MPS is not available.
- Memory check for fine-tuning, `ns.tune.memcheck`. `load_base` checks that the weights fit in available RAM (and free GPU memory on CUDA) before loading; `lora` estimates the memory a training step needs and refuses a job that would exceed `memory_fraction` (default 0.8) of what is free, with a breakdown and suggestions (`InsufficientMemoryError`). On CPU and Apple Silicon a watchdog stops training cleanly when available RAM falls below `memory_floor` (default 1 GiB or 5% of RAM); a GPU out-of-memory error also stops the run cleanly. Stopped runs keep their adapter and set `TuneResult.stopped_reason`, `ok=False`; `TuneResult.memory` records the estimate and peaks. The estimate was calibrated against measured peak memory on CPU (0.98–1.10x over eight configurations). The `finetune` extra now includes psutil.
- Adapter registry and lineage, `ns.tune.adapters`. `lora()` registers each adapter (`ad_…` ID from its weights and base; files copied into the registry) and `name=` numbers versions. `adapters.get/list_adapters/load/export` look adapters up by ID, name or `name@version`; `load` checks the base ID, `export` writes a peft adapter or, with `merged=True`, a full safetensors model; both refuse adapters whose run had errors unless `force=True`. `lora(resume_from=…)` continues an adapter and records the parent. `ns.tune.lineage()` / `format_lineage()` and `neuralsurgeon tune adapters|lineage|export`.
- LoRA fine-tuning, `ns.tune.lora(base, data, **settings)` (needs the `finetune` extra). A plain PyTorch loop over peft LoRA, recorded with the `light` profile, so every detector and the run UI apply. Rows can be prompt/completion (loss on the completion only), chat `messages` (loss on the last assistant turn) or plain `text`; `seq-cls` bases train on `text` + `label`. A seeded share of rows is held out and `eval/loss` is logged every `eval_every` steps. The adapter is saved to `<run>/adapter` with `neuralsurgeon.json` (base and dataset IDs, settings, metrics, findings). Training refuses to start when `max_length` cuts off every row's target.
- `overfitting` detector: validation loss (`eval/loss`, `val/loss`, …) climbs at least 10% above its minimum for the last two evaluations while training loss keeps falling. Zoo case `overfitting_small_dataset` and control `healthy_with_validation`, passing on 3 seeds at 150 and 200 steps under every profile. The zoo has 33 cases.
- Fine-tuning preview, `neuralsurgeon.tune` (plan: `docs/PERSONALIZATION.md`). `ns.tune.dataset()` versions a dataset (JSONL, JSON, CSV/TSV, a list of dicts, a Hugging Face dataset object or hub name) by hashing its rows in order: same rows give the same `ds_…` ID, any change gives a new one. It records row count, schema and a preview, and `verify()`/`iter_rows()` detect a changed source. `ns.tune.load_base()` imports a hub or local model and tokenizer (`causal-lm` or `seq-cls`), pinned to the resolved hub commit or the local files' content hash. Records go to a local registry (`$NEURALSURGEON_HOME`). CLI: `neuralsurgeon tune dataset|base|list`. New `finetune` extra.
- Four detectors, each with a planted zoo case and a healthy control that pass strict scoring on 3 seeds and under every profile: `ignored_labels` (nearly every label is -100), `padding_in_loss` (one token, usually padding, dominates the targets and nothing is ignored), `unshifted_labels` (labels equal the inputs and the loss collapses to ~0: the model copies its input) and `amp_scale` (a GradScaler whose scale stays below 1, or that keeps skipping steps). The zoo has 31 cases.
- Label statistics: when the model's forward gets `labels=` (Hugging Face convention), recording steps store the ignored share, the most common label and its share, and how often labels equal `input_ids`, with no host sync. `ns.log_labels()` / `Session.log_labels()` record them from loops that pass targets to the loss.
- `Session.add_state()` registers schedulers, scalers and other stateful objects created after the session started.
- `Run` keeps stat rows sorted by tensor and step with an offset per tensor, so `series()` is a slice: on a synthetic run of 2,000 tensors x 300 steps, reading every series takes 3 ms instead of about 0.6 s. `analyze()` accepts an open `Run`; the UI and MCP server reuse the cached one for a live run's findings and recompute them at most every 5 s.
- Benchmarks: `off + loss.item()` baseline, the `light` profile's recording steps timed against its off steps, and the memory held for update statistics (one copy of the parameters during an update-recording step; leave `"update"` out of `capture=` to avoid it). New CPU results at `c5003a8` in `benchmarks/results/2026-12-08-*`.
- `docs/PROFILES.md`: what each capture profile records, and which detectors pass the zoo under each, as measured. `standard` stays the default; under `light`, a run that blows up within a few dozen steps is reported as a NaN without the gradient explosion behind it.
- Zoo cases `saturated_tanh`, `adam_eps_too_large` and `unnormalized_inputs` (each passes on 3 seeds). An info-level detector (`input_scale`) counts as caught when it is present and nothing else is a warning. `update_ratio` and `activation_growth` are marked experimental: no natural planted bug separated them from the healthy controls (the healthy tiny decoder's median update ratio, 0.016, is within the range of learning rates 50x too high).
- `neuralsurgeon zoo --seeds N` runs every case on N random draws (model init, data, sampling), and `--profile` records the zoo with a capture profile; `run_case(seed=, profile=)` does the same from Python.
- Release mechanics: the version is `0.1.0.dev0` until the first tag; `docs/RELEASING.md` holds the 0.1.0 checklist; pushing a `v*` tag runs `.github/workflows/release.yml`, which checks that tag, version and CHANGELOG agree (`tools/release_check.py`), builds and smoke-tests the wheel, and creates a GitHub Release (no PyPI). SECURITY.md lists supported versions; blank issues are off and the issue chooser links to private advisories.
- A test reads the interfaces in `ui/src/api.ts` and checks that the server's `/runs`, `/run`, heatmap and histogram JSON has exactly the keys the UI declares.
- `Session.set_cadence()` / `restore_cadence()`, `emit_event()` and `flush()`: a public control API, which surgery and replay now use instead of the session's internals.
- `bisect()` replays one step first and raises `ReplayMismatchError` when its loss differs from the recording (wrong `batch_at` or `train_step`); `precheck=False` skips it. The replay contract (0-based steps, opt-in snapshots, Trainer-based runs cannot be replayed) is in the README, and `examples/replay.py` runs record, verify, bisect and a fix end to end.
- Terminal findings are actionable: each shows its detector id and a one-sentence summary; findings with a suggested intervention print the ready-to-paste `neuralsurgeon surgery …` command; warnings end with an `expect=[...]` hint for intended ones.
- Crash-safe artifacts: snapshots, the black box, the scheduler/scaler sidecar and `findings.json` are written to a temporary file and renamed, so a killed run never leaves a truncated one. A torn last line in `events.jsonl` is skipped with a warning; `load_snapshot(state=...)` falls back to the newest snapshot whose sidecar was written.
- Run format checks: a run from a newer NeuralSurgeon raises `UnsupportedFormatError`; a statistic missing from an older run reads as NaN. The format is documented in `docs/FORMAT.md`.
- Strict zoo scoring (`neuralsurgeon.zoo.diagnose`): the expected detector must rank first, other warnings must be declared side effects of the bug (`also=`), and a crashed detector fails the case. `neuralsurgeon zoo` reports bugs caught and healthy controls clean separately. New controls `healthy_regression` (MSE settling at ln 2) and `healthy_tiny_decoder` (causal transformer, AdamW, warmup).
- Runs record `loss_kind` (classification, binary, regression) read from the loss's autograd graph.
- Zoo cases `healthy_cnn` (CNN with BatchNorm, must stay clean) and `dead_conv_channels`.
- `docs/API.md`: API reference generated from the docstrings by `tools/gen_api.py`; a test fails when it is out of date.
- `torch.compile` support: compiled models record under their eager parameter names and, by default, with parameter-level statistics only, which keeps the compiled graph free of breaks. Activations on request with `capture=`.
- Tested on the oldest supported versions (torch 2.1, NumPy 1.24, pyarrow 14) and on Python 3.13 in CI.
- Code quality: ruff lint and format, mypy (`check_untyped_defs`), `py.typed`, coverage with an 85% floor, all in CI.
- Memory accounting: params, grads, optimizer state, activations saved for backward (and the CUDA peak) every `memory_every` steps. `neuralsurgeon memory RUN --batch N --budget 24GB` forecasts other batch sizes and the largest that fits; a `memory_pressure` detector warns when the CUDA peak passes 90% of the device; MCP gets `memory_forecast`.
- Distributed data parallel: one run per rank under a shared directory, a `rank_desync` detector (gradients not averaged, replicas drifting apart), and surgery applied on every rank at the same step. Integrations record every rank by default (`all_ranks=False` for rank 0 only).
- `neuralsurgeon mcp`: an MCP server for coding agents (runs, findings, per-layer series, rankings, snapshot diffs, live status; surgery with `--allow-surgery`).
- Capture profiles: `profile="light" | "standard" | "full"`. `light` is meant to stay on for long runs; explicit arguments override the profile. `neuralsurgeon check --profile`.
- `ns.experiment()`: compare intervention arms against a control from one snapshot, paired by seed, with optional `eval_fn`, and notes on the result's limits.
- Surgery: `pause` and `resume` ops (also a button in the UI); interventions log `requested_at` and `applied_at` wall-clock times.
- Replay: `state={...}` saves and restores LR schedulers and AMP scalers with every snapshot; Python `random` and NumPy RNG are restored too.
- `Replay.verify()` classifies a replay as exact, within tolerance, diverged, or without a reference. `BisectResult` reports `reproduced`, `monotone`, `interval` and notes; `strategy="linear"` is available.
- `inspect(expect=[...])`: findings of the named detectors are reported as info, marked "(expected)".
- Bug zoo: five healthy controls (gradient accumulation, a frozen backbone, a negative-valued loss, warmup and cosine decay, intentional single-batch overfitting).
- Benchmark: interleaved randomized trials, medians, IQRs, paired-ratio bootstrap intervals, an MLP and a transformer, snapshot cost and disk use per step. See [docs/BENCHMARKS.md](docs/BENCHMARKS.md).
- CI builds the wheel and sdist and smoke-tests the installed package.

- Snapshots write frozen parameters (a LoRA base model) once, to `snapshots/frozen-base.pt` with a SHA-256 per tensor, and refer to them by digest afterwards; loading verifies the digests (`SnapshotIntegrityError`). SmolLM2-135M with a rank-8 LoRA: 518.7 MB → 5.5 MB per snapshot. `Session(snapshot_frozen="every")` keeps full snapshots. `Run.snapshot_model_state()` returns a snapshot's complete state dict; checkpoint diffs read the new format.
- `neuralsurgeon.store.json_safe()`: replaces NaN and infinities with None so reports parse under strict JSON.

### Changed
- `neuralsurgeon ls` and `open` on a missing or empty directory print its absolute path and where the integrations write runs (`ls` exits 1); `open` on a busy port prints one line suggesting `--port 0` instead of a traceback. The README notes SSH port forwarding.
- CI: pushes run only on `main` and agent branches (other branches are tested through their PR), Python 3.11 joins the matrix, and ruff and mypy are installed from the `dev` extra so ruff is pinned in one place (pre-commit uses the same install).
- README leads with a one-minute `check` tour and an accurate status; experimental areas (live surgery, `experiment()`, DDP recording, memory forecast, MCP surgery) are labelled in the README, VISION and API reference. VISION states which phase gates are unmet. A test keeps the README detector table in sync with the detectors.
- Recording steps are cheaper on CPU: dead-unit counting uses `amax` (5–50× faster per activation, no transposed copy for conv maps) and the Adam eps statistic counts instead of building float copies (about 1.6× faster). Results are unchanged. Steps that record nothing skip the parameter loops and the eval-mode/missing-gradient checks.
- `frac_zero` is computed only for activations and parameter gradients, the kinds that show it. Weights, updates, Adam state and activation gradients skip the `count_nonzero` and read NaN. `standard` steps are about 8–11% faster on CPU ([docs/BENCHMARKS.md](docs/BENCHMARKS.md)).

### Fixed
- `ExperimentResult.to_dict()` emitted `NaN` (rejected by strict JSON parsers) for the metric and delta of a failed or diverged arm. Non-finite values are now `null`, and every run carries a `status` of "ok", "diverged" or "failed".
- `ns.experiment`: an arm that raised (for example a `freeze` change that left nothing to train, so `backward()` failed) aborted the whole experiment and discarded every other arm's result. The failure is now recorded on that arm (`ArmRun.error`, `ArmSummary.failed`, `delta()['failed']`, a note); the remaining arms still run, and the failed arm is never reported as best.
- The `lr` surgery operation and Replay's `lr` / `lr_scale` changes were undone on the next step by a registered LR scheduler (which recomputes the rate from its base rates), while reporting success. Both now rescale the scheduler's base rates by the same ratio, and undo restores them.
- Detectors no longer fail on a run that is still being written: statistics can reach disk before `tensors.json` names their tensor, and the `nonfinite` detector raised `IndexError`, which turned a real error into an info-level "detector failed" finding. `Run` now skips rows for tensors it cannot describe yet (`Run.undescribed_rows`).
- The recorder failed every recorded step on Apple Silicon (MPS): label statistics used `torch.mode`, which has no MPS kernel, and scalars were moved to the host as float64, which MPS does not support. Both found on an M4 Mac.
- Hugging Face model outputs (a `ModelOutput` with both `loss` and `logits`) now record the logits as `<output>`, so `loss_at_chance` and other output-based checks work on Hugging Face models.
- `vanishing_gradients` needs at least three recorded samples per layer. On very short runs it compared a single step-0 sample, where LoRA's A matrices get no gradient by design, and reported an error.
- `unshifted_labels` is skipped for runs that declare `labels_shifted_by_model` (set by `ns.tune.lora`), since Hugging Face causal LMs take labels equal to `input_ids` and shift them internally.
- Mixed precision with a GradScaler passed in `state=`: the recorded loss was `loss x scale` (it is now the loss); a step the scaler skipped merged into the next one (it is now its own step, with `amp/skipped` and `amp/scale` scalars); and `precision_headroom` raised an error on scaled gradients near the float16 limit, which is what loss scaling aims for (gradients are no longer checked under a scaler, and the expected inf/NaN gradients of a skipped step are not reported as non-finite).
- Tensor-valued scalars (loss, grad norm, logged values) reach the host in one copy per device per step instead of one each.
- `exploding_gradients` missed runs that go non-finite within a dozen steps (too few grad-norm samples); a short series that grows by more than 1000x before the NaN now counts. Found by running the zoo on more seeds.
- `neuralsurgeon surgery RUN op module=3` keeps the module name a string, so numbered `nn.Sequential` children can be targeted from the CLI.
- Distributed: a rank that cannot find rank 0's session (rank 0 not recording, or the ranks opened different numbers of sessions) now warns and logs a `distributed` event instead of silently recording alone. The writer's pending-bytes counter is updated under a lock.
- `loss_at_chance` no longer fires on regression or binary losses that happen to settle near ln(outputs).
- `activation_growth` treated the logits as a hidden layer when another head ran after them; layers shaped like the model output are now skipped as logits too.
- Detector crashes carry `evidence.detector_error`, so tools can tell them from ordinary info findings.
- Surgery validates before mutating: `reinit_units` (used by `reinit_dead` and by replay) checks that the plan's producer, norms and consumer exist in the live model with matching sizes, and that unit indices are unique and in range; replayed `lr` / `weight_decay` refuse when the recorded param-group count differs. A plan from another model now fails cleanly instead of partly rewriting weights.
- Dead units in conv networks were counted along the wrong axis. Activations (ReLU, GELU, ...) never matched the Conv/BatchNorm check, so an (N, C, H, W) output was treated as W units: dead conv channels went unreported, and `reinit_dead` could rewrite the wrong channels of a live model. The channel dim now follows the layer that produced the activation (dropout and other layout-preserving modules are skipped), in recording, surgery and checkpoint diff. `reinit_dead` now refuses to apply when the counted units don't match the producing layer.
- torch 2.1:
  - After the first `torch.compile`, optimizer step hooks stopped firing for every optimizer, so runs recorded nothing. Hook dispatch is restored.
  - Recording float16 tensors on CPU crashed (`aminmax`).
  - Surgery didn't reach the other ranks under DDP (`Store.check` is missing).
  - Activation memory measurement could switch off the user's own saved-tensor hooks for a step. It is now skipped where torch can't report them.
- The bug zoo skips cases the installed torch can't run (float16 matmul on CPU in torch 2.1) instead of failing.
- `exact_nonfinite` is per session; a second session no longer changes the first one's setting.
- Nested and multi-threaded sessions: the `backward` patch is shared and reference-counted, so closing sessions out of order no longer leaves it patched or loses the loss.
- The writer queue is bounded (256 MiB). Overflow drops batches, and the drops are counted in `meta.json` and logged as a `dropped_records` event.
- The black box records tensor versions and marks inputs modified in place after capture.
- Loss-spike detection is sign-safe; it no longer misfires on objectives that are negative.
- `update_every` counts recording steps, as `weight_every` already did. With `stats_every > 1`, updates were cloned on every recording step.
- The "gradients not cleared" check runs on recording steps only.

## 0.1.0 (development, not published)

- Phase 0: recorder, diagnosis engine, CLI, local UI, bug zoo.
- Phase 1: black box, snapshots, 6 new detectors, Lightning and Hugging Face integrations.
- Phase 2: time travel (replay, bisect, counterfactuals) and checkpoint diff.
- Phase 3: live surgery on running training.
