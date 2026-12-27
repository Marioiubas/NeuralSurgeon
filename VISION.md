# NeuralSurgeon — product vision

> **A flight recorder, diagnostician and operating theatre for neural network training.**
> Not "what does my model look like?" but "**why did my run break, where did it start, and what do I change?**"

---

## 1. The problem, sharpened

Today's tooling covers three things well:

| Need | Existing tools |
|---|---|
| Plot loss and metrics | TensorBoard, W&B, Aim, Neptune, MLflow |
| See the architecture and capture activations | TorchLens, Netron, torchview |
| Profile speed and memory | PyTorch Profiler, memory snapshots, Nsight |
| Interpretability on trained models | TransformerLens, nnsight, Captum |
| Training-health instrumentation (research) | Cockpit, WeightWatcher, `detect_anomaly` |

What's missing is the step between "the loss curve looks wrong" and "here is the fix." Engineers fill that gap by hand: they add `print(grad.norm())`, rerun for six hours, guess, and repeat. Debugging costs a lot because:

1. **Failures happen late and the cause happens early.** A NaN at step 40k usually starts as a drift that began at step 12k in one layer.
2. **Reproducing is expensive.** Without the exact batch, RNG state and weights, you can't replay the bad step.
3. **No one knows what healthy looks like.** "Is a gradient norm of 3e-4 in layer 17 bad?" depends on the architecture, the optimizer and the stage of training.
4. **Comparing checkpoints means looking at loss numbers.** Nobody can say what changed inside the model between two checkpoints.

**NeuralSurgeon's position:** the debugger that finds the cause of a training failure, places it in time and in the network, and lets you test a fix without restarting.

The name gives the product shape: **monitor → diagnose → operate.**

---

## 2. Core user experience

```python
from neuralsurgeon import inspect

with inspect(model, optimizer=opt):
    train(model, dataset)
```

Everything else is opt-in. Zero config gives you:

- automatic step detection (by hooking `optimizer.step()`; `ns.step()` is the manual fallback),
- per-layer statistics for activations, gradients, weights and optimizer state,
- a rule-based health monitor running in the background,
- a local UI at `http://localhost:7777` (or `neuralsurgeon open runs/`).

When something goes wrong, the UI doesn't show a chart first. It shows a **finding**:

```
⚠ Exploding gradient — high confidence
  First anomalous at step 12,288 in  blocks.17.attn.out_proj
  Spread to: blocks.18–23 within 400 steps; loss spike followed at step 12,710
  Evidence: grad-norm z-score 9.4 vs rolling baseline; Adam v̂ for this layer ~0 (eps-dominated)
  Likely causes: (1) LR warmup ended too early for this depth  (2) missing QK-norm
  Try:  ▸ Replay step 12,288   ▸ Clip this layer at 1.0 (live)   ▸ Compare with checkpoint 12k
```

Each finding gives **what**, **where**, **when it started**, **evidence**, **likely causes** and **one-click next actions**.

---

## 3. Expanded scope: eight modules

### 3.1 Flight Recorder (capture)
How you capture data at low overhead decides whether the product works.

- **Tiered capture:**
  - *Tier 0, always on (target under 2% overhead):* scalar stats per tensor, computed on the GPU with fused reductions: mean, std, RMS, abs-max, fraction of zeros, fraction of NaN/Inf, and a 64-bin log-scale histogram. Batched into one device-to-host copy per step.
  - *Tier 1, sampled:* full histograms, per-channel stats and attention entropy every N steps.
  - *Tier 2, triggered:* the **black box**. A ring buffer keeps the last K steps of full detail (inputs, RNG states, tensors for selected layers). When a trigger fires (NaN, a loss spike, a rule finding), the buffer is written to disk. The run gets its own crash recorder.
- **Snapshots for replay:** weights, optimizer state, RNG state (CPU, CUDA and dataloader workers) and the batch indices, every M steps.
- Works with `torch.compile` (stats as compiled-friendly ops, or hooks at graph-break boundaries), AMP, and gradient accumulation (statistics per micro-batch and per accumulated step).
- Integrations: plain loops, Lightning, the HF `Trainer`, Accelerate, FSDP/DeepSpeed, and JAX/Flax later through the same storage format.

### 3.2 Diagnosis Engine (the differentiator)
A library of **detectors**, each with a defined signal, a baseline model and a severity. The goal is to cover the failures that make up most real debugging time.

| Category | Detectors |
|---|---|
| Gradient flow | vanishing/exploding gradients by depth, gradient-norm spikes, layers with no gradient (detached graph, frozen by mistake), grad/weight update-ratio outliers |
| Activations | dead or saturated units (ReLU, GELU, tanh, sigmoid), activation growth across depth, massive activations or outlier channels, LayerNorm input blow-up |
| Attention (transformers) | entropy collapse, attention sinks, attention logit growth |
| Optimizer | Adam second moment eps-dominated, effective LR per layer, weight-decay vs update balance, momentum oscillation |
| Numerics | fp16/bf16/fp8 overflow and underflow headroom, loss-scaler backoff storms, catastrophic cancellation in softmax or LayerNorm, amax history for FP8 |
| Loss dynamics | spikes, plateaus, divergence, train/eval gap growth, slingshot/grokking patterns |
| **Code bugs** | missing `zero_grad` (gradient keeps accumulating), `model.eval()` left on during training (dropout/BN inactive), wrong loss reduction combined with accumulation, a parameter missing from the optimizer, data leaking across the batch dimension (gradient of sample i depends on input j), BN in train mode at inference |
| Data | duplicated batches, label/target distribution shift across steps, per-sample loss outliers (likely mislabeled), input statistics drift, dataloader epoch-boundary bugs |
| Distributed | per-rank gradient divergence, desynced parameters, stragglers, NCCL time share |

Key ideas:
- **Origin localization.** When several layers go bad, rank them by onset time and depth to find the earliest, the root cause rather than the symptoms.
- **Learned baselines.** Ship priors for "healthy" statistics per architecture family (ResNet, ViT, GPT-style decoder, diffusion UNet), built from healthy reference runs. Users can also mark a run as "golden" and use it as their baseline.
- **Pluggable detectors.** `@ns.detector` lets teams encode their own experience and share it.

### 3.3 Time Travel (replay and bisect)
- **Replay any step** from the nearest snapshot. Deterministic re-execution, with full tensors captured at every layer for that step only.
- **Bisect the first bad step:** "loss is NaN at step 40k" → binary search over snapshots → "the first non-finite value appeared at step 38,117, in `mlp.fc2`, on sample #2231 of the batch."
- **Counterfactual replay:** re-run steps 12k–13k with a change (lower LR, clipping, fp32 for one layer, a batch with sample #2231 removed) and overlay the result.

### 3.4 Checkpoint Diff
Your second pillar, made broader:
- **Weight level:** per-layer relative change, update direction (cosine to the previous delta), spectral analysis (singular-value spectrum and heavy-tail α, as in WeightWatcher), rank collapse.
- **Representation level:** CKA or SVCCA between checkpoints on a probe set; which layers changed their representations and which only rescaled.
- **Behavior level:** a prediction diff on a probe set. Which examples flipped, from correct to wrong and back, grouped by class or slice.
- **Neuron level:** units that died, were born or were repurposed.
- Works for "checkpoint A vs B in the same run", "run X vs run Y" (a hyperparameter change) and "base vs fine-tuned" (what fine-tuning or RLHF actually touched).

### 3.5 Live Surgery (intervene without restarting)
The feature that earns the name. Through a control channel from UI or CLI to the running process:
- change the LR, clipping or weight decay **per parameter group or per layer**,
- freeze or unfreeze layers, re-initialize dead units,
- force a layer to fp32, change the loss-scale policy,
- skip or quarantine specific samples,
- take a snapshot now, raise the capture tier for layer X for the next N steps.

Every intervention is logged to the run timeline, so the run stays reproducible.

### 3.6 Memory and Performance Lens
- A memory timeline per step: parameters, gradients, optimizer state, activations and fragmentation, attributed to modules.
- **OOM forecasting:** "at the current sequence-length schedule you will OOM at step ~51k."
- Activation-checkpointing advisor: which modules to checkpoint for the best memory/compute trade-off.
- Throughput breakdown with dataloader stall detection (CPU-bound vs GPU-bound).

### 3.7 Data Lens
- Per-sample loss and gradient-norm tracking, with sampling so it stays cheap.
- Lists of hardest, noisiest and most-forgotten examples ("learned at step 2k, forgotten at step 9k").
- Approximate influence: which training samples drove a given change (TracIn-style with low-rank projections).

### 3.8 Training CI and Automation
- `neuralsurgeon check train.py --steps 300`: a short smoke run with all code-bug detectors on, and a non-zero exit code on findings. Runs in GitHub Actions and posts a summary on PRs.
- **Golden-run regression tests:** "the statistics of this 500-step run must stay within tolerance of `golden/`". Catches silent changes to initialization, data pipelines or mixed precision.
- Alerts (Slack, webhook) from long runs.
- **An MCP server and query API**, so an AI coding assistant can ask the run directly: *"Why did loss spike at 12k?"* → it calls `findings(step_range=...)`, `layer_stats(...)` and `replay(...)`.

---

## 4. Architecture

```
┌───────────────────────────── training process ─────────────────────────────┐
│  model + optimizer                                                          │
│     │ hooks (fwd/bwd/optim)       on-GPU fused stat kernels                  │
│     ▼                                                                       │
│  Recorder ──► ring buffer (black box) ──► async writer thread               │
│     ▲                                         │                             │
│  Control channel (surgery) ◄── ZeroMQ/gRPC ──┐│                             │
└──────────────────────────────────────────────┼┼─────────────────────────────┘
                                               │▼
                          Run store:  Arrow/Parquet (stats, columnar, append-only)
                                      Zarr / safetensors (tensors, snapshots)
                                      DuckDB for queries
                                               │
                    Analysis server (Python, FastAPI + WebSocket)
                     • detectors (streaming + offline)  • diff engine  • replay orchestration
                                               │
                    UI (React + TypeScript; WebGPU for dense views)
                     • layer × step heatmaps (millions of cells)  • histogram ridgelines
                     • findings feed  • model graph with health overlay  • diff views
```

Design rules:
- **Never block the training loop.** All reductions stay on the device; one async copy per step; drop data rather than slow training.
- **Store stats as columns, not tensors.** Ten thousand layers × one million steps × 20 stats must stay queryable in milliseconds.
- **Open format.** The run store is documented, so others can build on it and JAX or other frameworks can write to it.
- **Local-first.** No account and no cloud needed. Team or hosted sharing comes later, as an optional layer.

**Why WebGPU:** a 96-layer model over 100k steps with 64-bin histograms is about 600M cells. Canvas and SVG can't render that interactively; GPU-rendered heatmaps with level-of-detail tiling can.

---

## 5. Positioning against the closest alternatives

- **vs TorchLens:** TorchLens captures everything about one forward or backward pass in great detail. NeuralSurgeon watches the whole run over time at low cost and diagnoses it. The two are complementary: "replay step 12,288" could hand off to a TorchLens-level capture.
- **vs W&B and TensorBoard gradient histograms:** these give passive, per-layer charts with no baselines, detectors, replay, diff or interventions.
- **vs Cockpit (research):** Cockpit has the right instincts but stays a research instrument tied to its backends. NeuralSurgeon aims to be production-grade, framework-integrated and action-oriented.
- **vs interpretability tools (TransformerLens, nnsight):** these explain what a trained model computes. NeuralSurgeon explains why training went wrong. The checkpoint-diff module is where the two meet.

**One-line pitch:** *"Sentry + git bisect + a debugger, for training runs."*

---

## 6. Roadmap

| Phase | Scope | Exit criteria |
|---|---|---|
| **0 — Proof (4–6 wks)** | `inspect()` context manager, Tier-0 stats, Parquet store, five detectors (vanishing/exploding gradients, dead units, NaN origin, missing `zero_grad`, eval-mode-during-train), a minimal React UI (findings feed plus a layer × step heatmap) | Under 3% overhead on GPT-2-small and ResNet-50; finds the bug in 5 deliberately broken reference scripts |
| **1 — Diagnose** | ~25 detectors, origin localization, black-box trigger capture, Lightning/HF integrations, `neuralsurgeon check` CLI for CI | 10 external users report a real bug found |
| **2 — Time travel and diff** | Snapshots, deterministic replay, bisect, checkpoint diff (weights, CKA, prediction flips) | Bisect finds the first bad step on a 10k-step run in under 10 minutes |
| **3 — Surgery** | Control channel, live per-layer LR/clip/freeze/precision changes, counterfactual replay | Interventions replay bit-for-bit (done) |
| **3.5 — Hardening** | Safe loading, bounded writer, nested sessions, complete replay state, `verify()`, capture profiles, server token, pause/resume, `experiment()`, healthy zoo controls (from an external review; see [docs/REVIEW_NOTES.md](docs/REVIEW_NOTES.md)) | A `light` profile under 3% on GPU (CPU: 0–6% across runs, all on recording steps; GPU not yet measured) |
| **4 — Scale** | FSDP/DeepSpeed per-rank views, memory forecasting, WebGPU views for 100+ layer models, MCP server | Works on a 7B-parameter multi-node run |
| **5 — Team** | Shareable run reports, a hosted viewer, a community detector registry, learned "healthy" baselines | |

**Where the gates stand (2026-12-07).** Most of the scope of phases 0–3 is built, but no exit gate has been met as written:
- **Phase 0:** the zoo passes (35/35 under strict scoring; 105/105 on 3 seeds), but overhead has only been measured on small CPU models. "Under 3% on GPT-2-small and ResNet-50" needs a GPU run.
- **Phase 1:** there are no external users yet. The project is now Apache-2.0 and set up to publish to PyPI; the gate can be tested once 0.1.0 is out.
- **Phase 2:** bisect works on synthetic runs; it has not been timed on a 10k-step run.

**Near-term priorities** are in [docs/ROADMAP.md](docs/ROADMAP.md): detector precision, the `check` workflow, and a measured GPU overhead. Live surgery, `experiment()`, DDP recording and the memory forecast are kept but frozen as experimental. FSDP/DeepSpeed, WebGPU views and the phase 5 Team features are off the near-term roadmap.

**Recommended MVP wedge:** start with the **"bug zoo" benchmark**, a public suite of around 30 deliberately broken training scripts (each with a known root cause), and score NeuralSurgeon on finding them. It serves as the test suite, the marketing demo and a credible differentiation claim all at once.

---

## 7. Risks and open questions

- **Overhead vs fidelity.** Hooks on every module can break `torch.compile` fusion. You'll need compile-aware instrumentation, which could take most of the engineering effort.
- **False positives.** One noisy detector and users ignore all of them. Ship confidence scores, show evidence, and let users mute findings.
- **Determinism for replay.** Nondeterministic CUDA kernels and dataloader worker state make exact replay hard. Fall back to "statistically equivalent" replay and say so clearly.
- **Scope creep.** Eight modules is a vision, not a v1. Phase 0–1 alone (capture plus diagnosis) is already a useful product.
- **Naming.** Settled: the product, package and CLI are all called **NeuralSurgeon** (`pip install neuralsurgeon`, `import neuralsurgeon`).

---

## 8. Example API surface (target)

```python
import neuralsurgeon as ns

# 1. Watch
with ns.inspect(
    model,
    optimizer=opt,
    run="gpt-small-lr3e-4",
    capture=ns.Capture(tier0=True, sample_every=100, blackbox_steps=8),
    snapshot_every=1000,
):
    for batch in loader:
        loss = model(batch).loss
        loss.backward()
        opt.step()
        opt.zero_grad()

# 2. Query
run = ns.open("runs/gpt-small-lr3e-4")
run.findings(severity=">=warning")
run.layer_stats("blocks.17.attn", stat="grad_rms", steps=(12_000, 13_000))

# 3. Time travel
bad = run.bisect(lambda s: not s.loss_is_finite)
trace = run.replay(step=bad.step, capture="full")

# 4. Diff
d = ns.diff("ckpt_10k.pt", "ckpt_20k.pt", probe=val_loader)
d.summary()
d.flipped_examples()
d.cka()


# 5. Custom detector
@ns.detector(severity="warning")
def residual_growth(stats):
    r = stats["resid_stream.rms"]
    return r.pct_change(window=500) > 0.5
```

```bash
neuralsurgeon open runs/                      # launch UI
neuralsurgeon check train.py --steps 300      # CI smoke test
neuralsurgeon diff ckpt_a.pt ckpt_b.pt --probe val.jsonl
neuralsurgeon mcp                             # expose runs to AI assistants
```
