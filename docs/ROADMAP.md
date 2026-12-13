# Roadmap and decisions

Produced by a multi-agent review on 2026-12-07: six independent analysts (architecture, engineering, performance, scope, developer experience, workflow), a skeptic who challenged every proposal, and a lead who wrote this document. File:line references are as of commit 341fc0c and will drift. Items are struck through as they land; see CHANGELOG.md for what shipped.


## 1. Vision and positioning

**Pitch:** NeuralSurgeon is pytest for training loops. Run your training script for 200 steps and it tells you which bug you have, where it started and how to fix it, and it fails CI if it finds one.

**Target user:** a researcher or ML engineer training or fine-tuning PyTorch models in eager mode, on one machine. They lose hours to code-level training bugs and they already have a dashboard such as W&B or TensorBoard.

**The wedge:** `neuralsurgeon check train.py --steps N` needs no code changes (it attaches at the first `optimizer.step()`, cli.py:74-131) and exits non-zero. It names code bugs that passive histogram tools do not report: grads_not_cleared, eval_mode_during_training, params_without_grad, repeated_batch, loss_at_chance and loss_sign (README "What it detects"). Time travel and bisect are the second pillar (timetravel.py:79-118, 297-312), but only after the wedge lands.

**One tagline** for both README and VISION. Today there are three: "flight recorder and diagnostician" (README:3), "flight recorder, diagnostician and operating theatre" (VISION title), and "Sentry + git bisect + a debugger" (VISION §5).

**Explicit non-goals for this cycle:**
- No new integration surfaces: no W&B/TensorBoard bridge, no plugin or entry-point loading, no service-layer refactor.
- No FSDP, WebGPU views or "Team" features.
- No attention-probability capture or attention detectors. Fused SDPA and flash attention do not expose the probabilities.
- No GPU performance claims of any kind until a measured GPU run exists.
- No redesign of the sampling model ("flat sentinel") and no `_foreach`/Triton reductions.
- License and publishing are decided (2026-12-08): Apache-2.0; release candidates to TestPyPI, then PyPI, by trusted publishing.

**Direction change (2026-12-08):** the owner set a wider objective: make training, understanding and personalizing models accessible to businesses without ML research teams. NeuralSurgeon grows a fine-tuning track (`neuralsurgeon.tune`: HF import, LoRA/QLoRA, dataset versioning, adapter registry and lineage, IntelligenceOS/CodeProof/ComputeMesh integration). The debugger stays the differentiator, and every tune job is instrumented. That lifts the "no new integration surfaces" non-goal for the tune track only. The plan, its items T1–T10 and the open questions are in [PERSONALIZATION.md](PERSONALIZATION.md).

---

## 2. Scope decisions

| Area | Decision | Reason |
|---|---|---|
| Recording core (hooks, `_stats`, writer) | **Keep, invest** | Sound design (device reductions, one host copy per step: recorder.py:738-741; bounded writer: store.py:53-58). Fix the conv-axis bug and make small CPU A/B-tested improvements only. |
| Detectors and analysis | **Keep, top priority** | This is the product. Precision is unmeasured: there are 2 MLP controls (zoo/__init__.py:105, 370), and `score()` hides crashes (zoo/__init__.py:422-426, analysis.py:1113). |
| `check` CLI | **Keep, make it the front door** | Lowest-friction adoption path and fits CI directly. |
| Zoo | **Keep, make it strict** | Today "17/17" measures recall only. It must also measure precision. |
| Time travel / replay / bisect | **Keep, document the contract** | Built and verified bit-for-bit on CPU. The contract (0-based steps, snapshot opt-in) is undocumented. |
| Web UI | **Keep, maintain only** | Needed for deep dives. Add a Python-side contract test and no new UI work. |
| MCP server | **Keep read-only path; surgery stays behind `--allow-surgery`** | A cheap differentiator for agent users. Mark MCP surgery experimental. |
| Live surgery | **Freeze, mark experimental** | Mutates live jobs. A confirmed bug exists (reinit_dead, below), and the other `_finish_*` paths need a validation audit. |
| `experiment()` / what-if | **Freeze, mark experimental** | Outside the unproven core. |
| DDP per-rank recording | **Freeze, mark experimental** | Fix only the cheap real issues (`pending_bytes` lock, a loud warning on prefix disagreement). |
| Memory forecast | **Freeze, mark experimental** | Shipped before the Phase 0 and 1 gates were met (VISION §6). |
| Checkpoint diff | **Keep, fix the axis bug** | Shares the conv-axis bug (diff.py:303). |
| torch.compile support | **Keep as is** | Activation hooks are already dropped under compile (recorder.py:253-256). |
| HF / Lightning integrations | **Keep as is** | Document that Trainer-based runs cannot be replayed. |
| W&B/TB bridge, plugin loading, service layer, heartbeat thread, foreach reductions, flat-sentinel `light`, attention detectors, FSDP, WebGPU | **Cut or defer** | Each adds surface area before the core is validated on real architectures, or depends on GPU data that does not exist. |

About 28% of package lines (surgery 910, mcp 495, experiment 327, memory 207, distributed 149) sit outside the unproven core (SCOPE lens). "Freeze" means keep the code and tests, mark the area experimental in README and docs/API.md with no stability promise, and add nothing new.

---

## 3. Architecture decisions

**Change:**

1. **Run format: version check plus schema-tolerant read (S).**
   - Today `FORMAT_VERSION` is written (store.py:33, recorder.py:413) and never read, and `Run.__init__` indexes columns by the current `STAT_NAMES` (store.py:316). Adding or renaming one stat therefore breaks every older run.
   - Change `Run.__init__` to read `meta['format_version']` and raise a clear error for unknown versions.
   - Read the stat columns that are actually present in the Parquet schema and fill missing ones with NaN.
   - Add `tests/test_store.py` with a round-trip test.
   - Not now: migration chains and version fields on snapshots or events. Add a golden run fixture at the moment 0.1.0 is tagged.
2. **Narrow public control API on Session (S).**
   - Today surgery uses `setattr` on Session cadence fields (surgery.py:640-643, 655-656), and both surgery and timetravel call the private `_writer` directly (surgery.py:355, 456-460; timetravel.py:217-218).
   - Add `Session.emit_event(step, type, **data)`, `set_cadence(**every)` and `restore_cadence()`, and switch those call sites over to them.
   - Not now: SnapshotManager, background saves, log-spaced retention, the RecordConfig dataclass, or any broader split of recorder.py.
3. **Indexed Run reader (M, after the correctness work).**
   - Today `series()` builds a full boolean mask on each call (store.py:379-380), and detectors call it in loops. `App._live_findings` calls `analyze(path)`, which bypasses the server cache and rebuilds Runs from disk (server.py:164-176, analysis.py:1103-1107).
   - Sort once by (tensor, step) and keep per-tensor offsets, so `series()` becomes a slice.
   - Let `analyze()` accept a `Run`, so the server reuses its cached one, and debounce live findings.
   - Not now: part compaction, incremental refresh and lazy column projection. Revisit them only if a synthetic large-run test, sized to stay cheap in CI, shows a problem. The figure "several GB every 5 s" is an extrapolation, not a measurement.
4. **Crash-safe artifacts (M).**
   - Add one `atomic_write` helper, based on the tmp+rename pattern at store.py:164-170. Use it for snapshots (recorder.py:974), the black box (recorder.py:943) and findings.json (analysis.py:1134).
   - Make the events.jsonl reader skip a malformed final line with a warning. Today a strict `json.loads` per line (store.py:330-335) makes the whole run unopenable.
   - Make `load_snapshot` fall back to the newest complete snapshot when the sidecar state is missing (store.py:456-458).

**Leave alone:**
- The measurement pipeline and the writer thread.
- The file-based surgery IPC (inbox, outbox, live.json).
- The detector registry, its fault isolation and the `expect` downgrade.
- `server.App` as the shared query object for HTTP and MCP. The mcp.py:29 import works, and no new frontend is planned.
- Heartbeat on step boundaries. If a real long-step false "stopped" appears, make the 15 s staleness threshold (surgery.py:840) configurable rather than adding a thread.
- Module boundaries in general. Do not split files to reduce line count.

---

## 4. Engineering and performance

### Correctness first

- **Conv channel-axis bug (confirmed, highest priority).**
  - `channel_dim_for` returns 1 only for Conv/BN modules (_stats.py:215-219). All three call sites pass the activation module: recorder.py:532, surgery.py:712, diff.py:303. For NCHW activations the "units" are therefore width columns.
  - As a result, dead conv channels are never reported.
  - `reinit_dead` maps W column indices onto conv channels and rewrites weights, BN statistics and optimizer state on a live job (surgery.py:713, 732-800), with no check that `len(alive) == plan['units']`.
  - No test or zoo case contains a Conv layer.
  - The fix must be tested against the amax-based `dead_fraction` path introduced in 341fc0c.
- **Surgery plan validation audit.** Check every `_finish_*` path in surgery.py for shape and length validation against the live model before mutating it. Do this before surgery is marketed anywhere.
- **`loss_at_chance` false positive (confirmed).**
  - The detector checks only that the loss tail is within 3% of ln(c) (analysis.py:806-830).
  - A 2-output MSE regression that settles near 0.69 therefore trips it.
  - Gate it on a classification signal, for example integer targets.
- **Strict zoo scoring.**
  - A "Detector X failed" finding fails the case.
  - Any serious finding from a detector outside the case's allowlist fails the case.
  - Add three CPU-tiny controls: CNN+BN, a tiny decoder (embedding, LayerNorm, AdamW with warmup) and a 2-output MSE regression. Run them at 1 seed in CI; `neuralsurgeon zoo --seeds N` covers more seeds locally.
  - The detectors with no zoo case (saturation, update_ratio, adam_eps, input_scale, activation_growth) each get a case or are marked experimental.
  - Until strict scoring lands, the README must say that the 17/17 figure measures recall only.
- **Small distributed fixes.** Lock `RunWriter.pending_bytes`, which is mutated from two threads (store.py:142, 163). Emit a loud `distributed` event plus a warning when rank prefixes disagree (distributed.py:23, 103-105).

### Performance: measured facts vs hypotheses

**Measured** (CPU, shared 4-vCPU VM, 2.1M-parameter MLP and 3.2M-parameter Transformer):

| Profile | MLP | Transformer |
|---|---|---|
| light | +12% [+2, +25] | +0.4% |
| standard | +75% | +37% |
| full | +588% | +319% |

- A recording step costs about +50% on the MLP (BENCHMARKS.md "Reading the numbers").
- No published number reflects HEAD: commit 341fc0c changed the recording path after the last measurement.

**Certain from reading the code, cost unmeasured:**
- A host sync on every step for the loss: `float(v.cpu())` at recorder.py:752-754 and `isfinite(loss).all()` at recorder.py:764-768.
- On recording steps, a sync from the probe-hook `bool()` (recorder.py:570).
- In the full profile, boolean-mask indexing in `log_hist` (_stats.py:203).
- Update tracking clones every parameter before the step (recorder.py:644-645/662). That is up to +1x parameter memory at peak, every 100 steps in light and every step in full.

**Hypotheses (do not claim any of these):**
- The syncs dominate GPU overhead.
- The per-tensor kernel launches (~8 per tensor, _stats.py:95-115) cost tens of ms per recording step on models with thousands of tensors.
- Per-module hook dispatch on steps that record nothing is significant on GPU.

**Plan, in order:**
1. **Benchmark truth pass (S, docs plus instrumentation).**
   - Fix the contradictions in BENCHMARKS.md. Line 24 says "re-measured", line 56 quotes the stale +3.7% [+1.3, +6.9] and [−2.1, +16.8], and line 74 says the table "predates this change".
   - Also fix README.md:414-418.
   - Add to the `overhead.py` env dict: git commit and dirty flag, UTC timestamp, CPU model, `torch.get_num_threads()`, and CUDA/driver version when present.
   - Commit the raw `--json` output under `benchmarks/results/`. A table generator with a staleness test is optional (S).
2. **Benchmark extensions (S).** Add to `overhead.py`:
   - a recording-step vs off-step time split;
   - peak memory (max RSS on CPU, `max_memory_allocated` on CUDA);
   - a baseline variant that calls `loss.item()` every step.

   A ~100M-parameter model is opt-in only and never runs in CI. Re-measure at HEAD only after the benchmark now running finishes, and commit that benchmark's result with its commit hash before any recording-path change lands.
3. **Semantics-preserving CPU micro-fixes (S each, each A/B tested with benchmarks/ab_raw.py):**
   - `log_hist` without boolean indexing (`where` plus histc or bincount, with non-finite values counted separately);
   - tensor arithmetic in place of `step.item()` (recorder.py:707);
   - cache the dropout/BN module list instead of walking `named_modules()` on each recording step (recorder.py:640-646);
   - vectorize `combine()`'s RAW_EXTRA loop with bincount (_stats.py:155-162).
4. **Update-tracking memory (S).** Clone to CPU memory (pinned on CUDA), or let users disable update tracking, and document the cost. Confirm the fix with the peak-memory measurement from step 2.
5. **Deferred until GPU data exists:** asynchronous loss and stats readback, dynamic hook install, foreach reductions, the flat-cost `light` redesign.

**Must be measured on a GPU before any claim:**
- overhead per profile on a realistic model (VISION §6 gate: under 3% on GPT-2-small and ResNet-50);
- host syncs per step (`torch.cuda.set_sync_debug_mode`);
- recording-step vs off-step time;
- peak-memory delta from update tracking;
- per-step jitter under DDP.

Until then, the GPU section of BENCHMARKS.md says "not measured".

**Defaults:** do not switch `inspect()` from `standard` (recorder.py:189) to `light` yet. Light omits `act_grad` (recorder.py:144-151). First build a detector × profile coverage table, from code reading or from a zoo run under light, publish it in the docs, and only then decide the default.

---

## 5. Workflow

**Building:**
- Pushes go directly to `claude/quirky-edison-f5z53l` and `main`, as the owner requires.
- Before any push to main, fetch and fast-forward. The local `main` ref is 18 commits behind origin.
- Only recording-path changes that are CPU A/B tested may land until GPU data exists.
- Every change to the stat schema bumps `FORMAT_VERSION` in the same commit.

**Review gates:**
- CI already covers lint, mypy, tests on 3.10/3.12/3.13, the oldest-versions job, the UI bundle check and the package smoke test.
- Add:
  - strict zoo scoring;
  - `tests/test_store.py`;
  - a Python-only UI contract test in test_server_cli.py that asserts the key sets of `/run` and `/runs` match a list mirrored from ui/src/api.ts (no vitest);
  - a README detector-table vs registry test, following the API.md freshness-test pattern.
- Each new detector needs a zoo case and a healthy control (CONTRIBUTING.md already requires the zoo case).

**CI hygiene (S):**
- Restrict `on: push` to `main` and the claude branch, to remove duplicate PR runs.
- Fix the Python 3.11 classifier mismatch: add 3.11 to the matrix or remove the classifier.
- Make `.pre-commit-config.yaml` the single source of the ruff pin. Today ruff is pinned in three places.
- No composite checkout action.
- No constraints file yet. Add one only if an upstream release actually breaks main.

**Release:**
- Set `__version__` to `0.1.0.dev0` (neuralsurgeon/__init__.py:17), and ui/package.json to match.
- Add `docs/RELEASING.md` with the 0.1.0 checklist:
  - main is green;
  - the zoo passes under strict scoring, both on main and in the wheel smoke test;
  - CHANGELOG has a dated 0.1.0 section with "Unreleased" and "development, not published" folded in;
  - the API.md and benchmark docs are fresh;
  - every number traces to committed JSON, and GPU is stated as "not measured";
  - SECURITY.md says "Supported versions: latest 0.x only";
  - `.github/ISSUE_TEMPLATE/config.yml` disables blank issues and links to the private advisory;
  - install instructions are `pip install git+https://…@v0.1.0` or the GitHub Release wheel;
  - LICENSE (Apache-2.0) is present; release_check.py refuses to release without it;
  - the golden-run fixture is added at tag time.
- Add `.github/workflows/release.yml`, triggered on `v*` tags. It builds, asserts that the tag equals `v` + `__version__` and that the CHANGELOG heading is dated, and attaches the wheel and sdist to a GitHub Release.
- **Publishing (decided 2026-12-08):** pre-release tags upload to TestPyPI, final tags to PyPI, both by trusted publishing (OIDC, no stored token).

---

## 6. Roadmap

### Now

| # | Item | Effort | Files | Done when |
|---|---|---|---|---|
| ~~N1~~ | ~~Fix conv channel axis; reinit_dead guard~~ (done) | S | `_stats.py`, `recorder.py`, `surgery.py`, `diff.py`, `zoo/__init__.py`, `tests/test_surgery.py`, `tests/test_zoo.py` | One helper is used at recorder.py:532, surgery.py:712 and diff.py:303. `_finish_reinit` raises SurgeryError when `len(alive) != plan['units']`. A `dead_conv` zoo case passes and a healthy CNN+BN control has no warnings, both exercising the amax-based `dead_fraction` path. A surgery test shows reinit_dead on a CNN touches only the truly dead channels. |
| ~~N2~~ | ~~Surgery plan-validation audit~~ (done) | S | `surgery.py`, `tests/test_surgery.py` | Every `_finish_*` path validates shapes and lengths against the live model before mutating it. There is a test per op for a mismatched plan. |
| ~~N3~~ | ~~Strict zoo scoring plus controls; `loss_at_chance` gate~~ (done, including `--seeds` and cases for 3 of the 5 untested detectors; `update_ratio` and `activation_growth` are marked experimental) | M | `zoo/__init__.py`, `analysis.py`, `tests/test_zoo.py`, `cli.py` (`--seeds`) | Detector-failure findings and serious off-allowlist findings fail a case. The CNN+BN, tiny-decoder and 2-output-MSE controls pass at 1 seed in CI, and the MSE control does not trigger `loss_at_chance`. Each of the 5 untested detectors has a case or is marked experimental. `neuralsurgeon zoo` prints a precision/recall table from measured output. |
| ~~N4~~ | ~~Benchmark truth pass~~ (done) | S | `docs/BENCHMARKS.md`, `README.md`, `benchmarks/overhead.py`, `benchmarks/results/` | No contradictory numbers remain. The env dict has commit, dirty flag, timestamp, CPU model and thread count. The running benchmark's JSON is committed with its commit hash. The GPU section says "not measured". |
| ~~N5~~ | ~~README rewrite (`check` first, 60-second tour, consistency) |~~ (done) | S | `README.md`, `VISION.md` | The top shows a git+https install with extras, `neuralsurgeon check examples/buggy_train.py --steps 100` and `python examples/quickstart.py && neuralsurgeon open runs`. Every snippet uses `import neuralsurgeon as ns`. The status line (README:22) is fixed, `rank_desync` is in the detector table, and README:372-374 no longer uses undefined variables. There is one tagline. The 17/17 claim is qualified as recall-only until N3 lands. Frozen areas are labelled experimental. |
| ~~N6~~ | ~~README detector-table guard test |~~ (done) | S | `tests/` | The test fails when the README table and the detector registry differ. |
| ~~N7~~ | ~~Freeze scope in docs |~~ (done) | S | `VISION.md`, `README.md`, `docs/API.md` | Surgery, experiment, DDP, MCP surgery and memory forecast are marked experimental. VISION §6 states plainly that the Phase 0 and 1 gates are unmet. FSDP, WebGPU and Team are removed from the near-term roadmap. |

### Next

| # | Item | Effort | Files | Done when |
|---|---|---|---|---|
| ~~X1~~ | ~~Crash-safe artifacts~~ (done) | M | `recorder.py`, `store.py`, `analysis.py`, `tests/test_safety.py` | One `atomic_write` helper is used for snapshots, the black box and findings.json. A truncated trailing events.jsonl line produces a warning instead of an error. `load_snapshot` falls back to the newest complete snapshot. Fixture tests that truncate files pass (at most one subprocess SIGKILL test). |
| ~~X2~~ | ~~Format version check plus schema-tolerant read~~ (done) | S | `store.py`, `tests/test_store.py`, `docs/FORMAT.md` | An unknown `format_version` raises a clear error. A run missing one stat column opens with NaN for that column. A round-trip test passes. |
| ~~X3~~ | ~~Actionable CLI findings~~ (done) | S | `analysis.py` (`format_findings` 1151-1170), `cli.py` | Output shows the detector id, the summary, a ready-to-paste `neuralsurgeon surgery …` line per action, and an `expect=[...]` hint for warnings. |
| ~~X4~~ | ~~Empty-state and port-in-use messages~~ (done) | S | `cli.py`, `server.py`, `README.md` | `ls` and `open` on an empty or missing root print the absolute path and a hint about HF/Lightning output directories. EADDRINUSE gives a one-line error that suggests `--port 0`. The README has an `ssh -L` note. |
| ~~X5~~ | ~~Replay contract docs plus example plus bisect precheck~~ (done) | M | `timetravel.py`, `README.md`, `examples/replay.py` | The docs state 0-based steps and that snapshots are opt-in, and the README and timetravel.py:13-14 examples agree. The docs say Trainer-based runs cannot be replayed. `examples/replay.py` runs end to end. `bisect()` checks one step first and raises a clear message if `batch_at` does not reproduce it. |
| ~~X6~~ | ~~Session public control API~~ (done) | S | `recorder.py`, `surgery.py`, `timetravel.py` | No `setattr` on Session cadence fields and no `_writer` access remain outside recorder.py/store.py. Replay determinism tests still pass. |
| ~~X7~~ | ~~CPU micro-fixes plus update-tracking memory~~ (done: measurement, memory documented and testable; no new micro-fix met the A/B bar) | S | `_stats.py`, `recorder.py`, `benchmarks/overhead.py`, `benchmarks/ab_raw.py` | Each change has a committed paired A/B result. `overhead.py` reports the recording/off-step split, peak memory and a `loss.item()` baseline. Update clones go to CPU or can be disabled, the memory cost is documented, and the peak-memory delta is measured on CPU. |
| ~~X8~~ | ~~Detector × profile coverage table~~ (done) | S | `docs/`, `README.md` | The table, from code reading or a zoo run under light, is published. The decision on the default profile is recorded with it. |
| ~~X9~~ | ~~Small DDP fixes~~ (done) | S | `store.py`, `distributed.py` | `pending_bytes` is locked, and prefix disagreement emits a `distributed` event plus a warning. |
| ~~X10~~ | ~~Python UI contract test~~ (done) | S | `tests/test_server_cli.py` | The test asserts that the `/run` and `/runs` key sets match a list mirrored from ui/src/api.ts. |
| ~~X11~~ | ~~Release mechanics~~ (done) | M | `neuralsurgeon/__init__.py`, `ui/package.json`, `CHANGELOG.md`, `docs/RELEASING.md`, `.github/workflows/release.yml`, `SECURITY.md`, `.github/ISSUE_TEMPLATE/config.yml` | Version is `0.1.0.dev0`. RELEASING.md has the checklist from §5. release.yml builds, checks that the tag, version and CHANGELOG agree, and creates a GitHub Release. There is no PyPI step. |
| ~~X12~~ | ~~CI hygiene~~ (done) | S | `.github/workflows/ci.yml`, `.pre-commit-config.yaml`, `pyproject.toml` | No duplicate PR runs. The classifiers match the matrix. Ruff is pinned in one place. |

### Personalization track

Items T1–T10 are specified in [PERSONALIZATION.md §3](PERSONALIZATION.md#3-p0-track). T1, T4, T2 and T5 are done (a usable local loop), with a pre-flight memory check and a RAM watchdog. T7/T6 on the owner's Mac (M4) are done: two MPS bugs fixed, overhead and memory measured. Next: T7/T6 on the GTX 1080, T10 and T9. T8 waits for IntelligenceOS to exist. Owner decisions are in PERSONALIZATION.md §5.

### Later

| # | Item | Effort | Files | Done when |
|---|---|---|---|---|
| ~~L1~~ | ~~Indexed Run reader plus reuse of the cached Run in live findings~~ (done: 2000 tensors x 300 steps, every series in 3 ms instead of ~0.6 s, analyze 0.08 s; no compaction needed) | M | `store.py`, `analysis.py`, `server.py`, `mcp.py` | `series()` is a slice. `analyze()` accepts a Run and `_live_findings` passes the cached one, debounced. A synthetic large-run test with a cheap budget passes. Compaction is added only if that test shows a need. |
| ~~L2~~ | ~~LLM-style data-sanity detectors (padding/ignore_index share of loss, label shift) and a GradScaler backoff detector~~ (done: `ignored_labels`, `padding_in_loss`, `unshifted_labels`, `amp_scale`; the scaler signals were not recorded before, so label and GradScaler capture were added too, which also fixed three AMP recording bugs) | M | `analysis.py`, `zoo/__init__.py` | Only after N3. Each detector has a zoo case plus a healthy control and passes strict scoring. No downloaded models are used. |
| L3 | GPU measurement (owner-provided hardware) | S to run | `benchmarks/overhead.py`, `benchmarks/results/`, `docs/BENCHMARKS.md` | Raw JSON from a real `--device cuda` run is committed with provenance, and the Phase 0 gate is reported as met or not met. Only then are the async readback, foreach and dynamic-hook items reconsidered. |
| L4 | Golden-run fixture | S | `tests/test_store.py`, `tests/fixtures/` | Added in the commit that tags 0.1.0. Every later version opens and analyzes it. |

---

## 7. Open decisions for the owner

1. **Tagging 0.1.0:** when the first tag is cut, once the RELEASING.md checklist passes.
2. ~~**PyPI**~~ decided: TestPyPI for release candidates, then PyPI.
3. ~~**License**~~ decided: Apache-2.0.
4. **GPU access:** whether to run `benchmarks/overhead.py --device cuda` on real hardware, or to register a self-hosted GPU runner. Until then no GPU numbers are published and the VISION Phase 0 gate stays open.
5. **Default profile:** after the coverage table (X8), whether `inspect()` defaults to `light` (cheaper, but may lose act_grad-based detectors) or stays on `standard`.
6. **Branch protection:** optional. Requiring PRs plus green CI for main would change the current direct-push arrangement, so it is offered as a suggestion only.
7. **Experimental areas:** whether surgery, experiment, DDP, memory forecast and MCP surgery stay in the package as experimental or move behind an extra or a separate module. 
8. **Tagline:** final wording of the one-sentence pitch, which goes into both README and VISION.
9. ~~**Personalization track**~~ decided 2026-12-08; see [PERSONALIZATION.md §5](PERSONALIZATION.md#5-owner-decisions-2026-12-08).
