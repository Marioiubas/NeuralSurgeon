# Notes on the external review (v0.1)

An AI-written review of commit `59ecbe8` proposed priorities P0–P2, a version roadmap, a "Lab" and "Studio", and a v0.2 plan. Each claim below was checked against the code before deciding. "Confirmed" means it was reproduced, not taken on trust.

## What the review got right (fixed)

| Claim | Check | Outcome |
|---|---|---|
| Checkpoints load with `torch.load(weights_only=False)` | Confirmed in three places (diff, snapshots, black box) | Everything loads with `weights_only=True`. Files that need more raise `UntrustedFileError`; `trust=True` / `--trust` opts in. |
| The writer queue grows without bound if the disk is slow | Confirmed | The queue is bounded by bytes (256 MiB). When full, batches are dropped and counted, and the run gets a `dropped_records` event and a `dropped_records` field in `meta.json`. |
| The black box keeps references, so in-place changes to inputs alter what it saved | Confirmed | Version counters are recorded at capture time; the dump marks `modified_after_capture`. It stays reference-only (copies cost memory traffic every step); this is documented. |
| Nested or concurrent sessions break the `backward` patch | Reproduced: closing out of order left `backward` patched and lost the loss | One shared dispatcher with reference counting; a per-thread stack of sessions; `current()` picks the innermost. Tested with out-of-order close and threads. |
| Replay state is incomplete | Confirmed for LR schedulers and AMP scalers | `state={"sched": ...}` saves and restores them with every snapshot. Their state is written just before the next optimizer step, so it matches the weights. |
| Bisect can't tell a non-reproducible run from a clean one | Confirmed | `BisectResult` reports `reproduced`, `monotone`, `interval` and notes; `Replay.verify()` classifies a replay as exact, within tolerance, diverged or no reference. |
| Overhead numbers come from min-of-2 timings including start-up | Confirmed | `benchmarks/overhead.py` now interleaves randomized trials, times only steps, and reports medians, IQRs and paired-ratio bootstrap intervals; see [BENCHMARKS.md](BENCHMARKS.md). |
| There should be a cheap always-on mode | Agreed | Capture profiles `light`, `standard`, `full`. |
| The surgery endpoint needs authentication on shared machines | Agreed: other users on a GPU node can reach `localhost` | Jupyter-style token for the whole API (cookie set from `?token=`), on by default. |
| Pause, and timestamps on interventions | Agreed | `pause` / `resume` ops; every intervention logs `requested_at` and `applied_at`. |
| Compare interventions, not only replay one | Agreed, scoped down | `ns.experiment()`: arms from one snapshot, paired by seed, with its limits printed. Local and Python-only. |
| Detectors need healthy controls | Agreed | Five healthy controls in the zoo, a sign-safe spike rule, and `expect=` for deliberate patterns. |
| Packaging should be tested | Agreed | CI builds the wheel and sdist, installs into a clean venv and checks the CLI and UI bundle. |

Found during the audit, not in the review: Python's `random` and NumPy RNG state weren't restored on replay. Fixed, so loops that shuffle with `random` replay exactly.

## What the review got wrong

- It lists live surgery as pending. It had shipped by the time of review (Phase 3, commit `62b9586`).
- Its charts and figures are simulated, not measurements of this code. None are used here.

## Declined or deferred, and why

- **Surgery off by default.** The file channel (`<run>/control/inbox`) has the same trust boundary as the run directory itself: whoever can write commands there can also overwrite the snapshots. The network side is what needed protecting, and the token does that.
- **ComputeMesh / distributed orchestration.** Out of scope until single-process FSDP/DDP capture is tested.
- **Full "Studio" redesign.** The UI is functional; redesigning it now would cost more than the remaining correctness work. Revisit once the API is stable.
- **Six separate documents.** Consolidated into README, this file, `SECURITY.md`, `CHANGELOG.md` and `docs/BENCHMARKS.md`.
- **The version roadmap.** VISION.md's phases stay the plan; versions follow releases.
- **A 30-case zoo now.** Cases are added when a detector changes, with a healthy control for each pattern that could false-fire.
- **GPU benchmarks.** No GPU was available. No GPU numbers are published until they are measured; the script runs with `--device cuda`.

## Left to the owner

- **License.** The repository has none, so it is not open source yet. Apache-2.0 is a reasonable default for a developer tool (explicit patent grant); MIT if simplicity matters more. Choosing is the owner's call.
- **Publishing to PyPI.** Packaging is tested in CI; nothing is published without the owner's go-ahead.

## Known gaps after this round

- `exact_nonfinite` is a module-level switch, so nested sessions with different settings share it.
- The `standard` profile costs +40–100% per step on small CPU models: every tensor is reduced every step. Use `light` for always-on monitoring.
- The loss is copied to the host every step (one sync), in every profile.
