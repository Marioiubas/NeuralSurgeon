# Campaign IV results (running record)

This record is updated as workstreams run. Every entry gives a status label, as defined in
`NEURALSURGEON_MASTER_ROADMAP.md`. **Nothing here is independently accepted.**

Last update: WS3k executed (2026-12-22).

## Executed

| Item | What ran | Outcome | Raw output |
|---|---|---|---|
| Phase 0 reproduction | `experiments/campaign4/phase0/repro_findings_6f4e202.py` against the code at `6f4e202` | All five findings NS-01…NS-05 reproduced on the old code (see the table below). | `benchmarks/open_models/campaign4/phase0/repro_6f4e202.json` |
| Phase 0/1 regression suite | `pytest` on the full repository with `CODEPROOF_BIN` set to a local CodeProof 0.34.0 build | 276 passed, 4 skipped (lightning and MPS, environment-only). This is an implementer self-test, not independent evidence. | CI log on push |
| Data audit of Campaign III extraction | Re-reading `experiments/personalization/campaign3/data.py` splits | 24-SKU catalog; training uses all 24; the test split uses 22, all of them in training; 0 test e-mails byte-identical to training. **The Campaign III 60/60 extraction result does not separate skill from catalog memorization.** | This file; `CAMPAIGN_IV_PROTOCOL.md` §3.1 |
| WS3 efficiency (A4) | `experiments/campaign4/ws3/eff.py`, 12 arms × 180 items | The 1.5B prompted model (161) and the 0.5B adapted model (157) were not distinguished, p = 0.29. The 0.5B adapter is recommended: 4.5× faster. Every int8 dynamic-quantized arm scored 0/180. | `benchmarks/open_models/campaign4/ws3/` |
| WS3b int8 follow-up (A6) | `experiments/campaign4/ws3b/eff_b.py`, 14 arms × 180 items | torchao int8 weight-only and per-token W8A8 were not distinguished from fp32 (Q1–Q4). bf16 matched fp32 and was 2.4–3.1× faster. The WS3 int8 failure is specific to `torch.ao`. The A4 rule recommends 1.5B bf16; that outcome depends on the reference arm. | `benchmarks/open_models/campaign4/ws3b/` |
| WS3c 1.5B adapter and fixed-reference rule (A11) | `experiments/campaign4/ws3c/eff_c.py`: three 1.5B LoRA adapters (WS2 recipe), fp32 and bf16; re-timed 0.5B and 1.5B bf16 arms | The 1.5B adapter scored 164/180 on all seeds; it beats the 0.5B adapter narrowly (7 vs 0, Holm p = 0.047) and is not distinguished from the prompted 1.5B model (3 vs 0). Under a fixed reference (`L-R`), all four candidates are acceptable, and the **0.5B adapter in bf16** is recommended at the 0.80 floor (0.40 s/query); at the 0.90 floor only the **1.5B adapter in bf16** qualifies (0.96 s/query). The project owner set the 0.90 floor, so the 1.5B adapter in bf16 is the configuration of record (not a promotion). | `benchmarks/open_models/campaign4/ws3c/` |
| WS3d fresh-item check (A12) | `experiments/campaign4/ws3d/eff_d.py`: 600 new items; the configuration of record, its two other seeds, the 1.5B prompt and the 0.5B adapter | **The configuration of record is below the 0.90 floor on fresh items**: 481/600 = 0.80 (Wilson 0.77–0.83). No tested configuration meets 0.90. The 1.5B adapter beats the 0.5B adapter (33 vs 2, Holm p = 7e-8) and is not distinguished from the 1.5B prompt. Exploratory: 100 of the 119 misses are items where retrieval did not return the gold SKU. Reported to the owner; the configuration of record is not changed by an agent. | `benchmarks/open_models/campaign4/ws3d/` |
| WS3e retrieval fixes (A13) | `experiments/campaign4/ws3e/eff_e.py`: configuration of record with three retrievers, and the prompted 1.5B model, on 600 new items | **A plural-normalizing retriever lifts the configuration of record from 0.855 to 0.997** (85 vs 0, Holm p = 1e-25), confirmed above the 0.90 floor (lower bound 0.988). Top-8 retrieval also clears it (0.963) but is worse than the fix (21 vs 1). The adapter and the prompt are not distinguished once retrieval is fixed. The fix mirrors the generator's plural rule, so it shows the mechanism, not real-world robustness. Reported to the owner as a candidate change; not applied. | `benchmarks/open_models/campaign4/ws3e/` |
| WS3f noisy mentions (A14) | `experiments/campaign4/ws3f/eff_f.py`: 4 retrievers and the 1.5B prompt on 600 synthetic items with typos, synonyms, format noise and distractors | **The plural fix does not hold: 0.57**, below 0.90 on every noise type except distractors. A character-trigram retriever reaches 0.885 (199 vs 10 over the fix, Holm p = 2e-46), also below 0.90; synonyms are its main failure. No configuration meets the floor; nothing is recommended or changed. | `benchmarks/open_models/campaign4/ws3f/` |
| WS3g bilingual retrieval with oracle (A15) | `experiments/campaign4/ws3g/eff_g.py`: trigrams, trigrams + aliases, multilingual embeddings, RRF hybrid, hybrid + reranker and an oracle, on 720 English/Greek synthetic items | **No retriever reaches 0.90.** Best: trigrams + aliases, 0.695 (English 0.881, Greek 0.417). All four beat plain trigrams; the reranker adds nothing significant and costs 1.8 s/query. The registered oracle (0.555) is not an upper bound. Greek fails mainly on the action field, a model limit. Every arm silently guessed a code on 120/120 ambiguous requests. | `benchmarks/open_models/campaign4/ws3g/` |
| WS3h abstain and clarify (A16) | `experiments/campaign4/ws3h/eff_h.py`: seven ways to ask back, on 420 clear and 300 unclear English/Greek synthetic items | **No method is good enough** (ask on ≥ 0.90 of unclear and ≤ 0.10 of clear). Without one, the system guesses on 300/300 unclear requests. The best detector asks on 265/300 but also on 160/420 clear ones; a prompt instruction asks on 119/300 and needlessly on 14. | `benchmarks/open_models/campaign4/ws3h/` |
| WS3i cleaner oracle (A17) | `experiments/campaign4/ws3i/eff_i.py`: the correct row alone, or with the best retriever's own rivals, on WS3g's 600 seen items | **Even with the correct row alone the model scores 0.785**, below 0.90. English is then 360/360; Greek is 111/240 because the action is wrong. Of the best retriever's 183 errors, 9 are retrieval, 58 are choosing a rival and 116 remain with the correct row alone. | `benchmarks/open_models/campaign4/ws3i/` |
| WS3k corrected ask-back rule (A20) | `experiments/campaign4/ws3k/eff_k.py`: a rewritten rule on 720 clear and 480 unclear new items, with independently written wording | **Better than the old rule, still not good enough:** asks on 375/480 unclear (0.78; 0.90 needed) and 107/720 clear items (0.15; 0.10 allowed). It breaks on ways of saying "X, not the Y" that it was not built for. Taking the code from the catalog instead of the model cut silent wrong codes (secondary). | `benchmarks/open_models/campaign4/ws3k/` |
| WS4 Recovery Lab (A3) | `experiments/campaign4/ws4/lab.py`, 130 test runs on seeds 0–9 | Surgery recovered lr_spike and dead_layer 10/10 with no recomputation. Clipping failed on input_scale (0/10), where rollback won. The lower loss of surgery than rollback reflects an overfitting baseline, not better recovery. | `benchmarks/open_models/campaign4/ws4/` |
| WS4b Recovery Lab follow-up (A5) | `experiments/campaign4/ws4b/lab_b.py`, 160 runs on seeds 10–19 | Dead layer: `reinit_dead` recovered 10/10, beating removal alone (Holm p = 0.012). lr_spike: surgery equals removing the fault (8/10); the WS4 claim does not replicate. input_scale: surgery 4/10, while a plain lr cut reached 9/10. Rollback recovered 10/10 everywhere at 105 steps. | `benchmarks/open_models/campaign4/ws4b/` |
| WS5 gated-memory isolation (A7) | `experiments/campaign4/ws5/gate5.py`: 5 test conditions, τ calibrated on pseudo-tenants | **No gate isolates tenants.** Calibrated τ (W1) and centering (W2) both significantly raised tenant-B unchanged answers (0.29 → 0.42 → 0.71), but none came close to 0.95, and leaks stayed at 16 or more. Only per-tenant routing (V2) isolates: 1.00 unchanged, 0 leaks. | `benchmarks/open_models/campaign4/ws5/` |
| WS5b deployment-size gate calibration on fresh facts (A8) | `experiments/campaign4/ws5b/gate5b.py`: 100 fresh facts, τ calibrated on 25-fact banks, bank-size probe, 7 test conditions | **Small-bank calibration over-states isolation** (B0, B1 significant). Deployment-size τ isolates better (X0, X1: 0.31 → 0.82 unchanged for V0) but **no gate isolates tenants** at a usable τ: the only isolating τ (0.975) drops tenant-A held-out to 0.18. Routing (V2) isolates. | `benchmarks/open_models/campaign4/ws5b/` |
| WS5c weight-edit scaling to N = 50 (A9) | `experiments/campaign4/ws5c/scale5c.py`: gated, MEMIT, sequential ROME and locality-covariance ROME at N ∈ {1, 5, 10, 25, 50} | **Interference grows from 25 to 50 edits** for both ROME arms (D1, D3); MEMIT not distinguished (already near floor). The locality covariance reduces interference at N = 50 (C1) but does not prevent it (efficacy 1.00 at N = 10 → 0.42 at 50). Gated memory recalls more than any weight edit at N = 50 (C2: 0.69 vs 0.32). Reviewer's ROME 17 / MEMIT 4 leaks reproduced; they reflect damage, not isolation. | `benchmarks/open_models/campaign4/ws5c/` |
| WS5d steering on exactly checkable output (A10) | `experiments/campaign4/ws5d/steer5d.py`: 120 fresh tickets, 13 arms, Campaign III settings fixed; 40 fresh off-task prompts | **The optimized prompt beats steering** on short replies with the required facts (0.64 vs 0.28, Holm p = 2.4e-7) and on fact retention (0.73 vs 0.43). Steering beats base and a random direction, so the effect is real but less useful. The probe gate left 40/40 fresh off-task replies identical. Steering strength is not a graded control: α 0.5 → 1.0 collapses replies to 1–2 words. | `benchmarks/open_models/campaign4/ws5d/` |

### Phase 0 reproduction detail

On the old code, every finding reproduced:

| Finding | Old behaviour observed |
|---|---|
| NS-01 | The winning manifest's artifacts were `["catalog"]`, the same as the LoRA-only candidate. |
| NS-02 | An unsigned dict supplied by the caller was promoted, with approver `"anyone at all"`. |
| NS-03 | A candidate with a 0.5 rate was recommended against a 0.9 minimum. A hybrid containing personal data was recommended. |
| NS-04 | The request id was unchanged after changes to data, timeout, memory, environment and attempts. |
| NS-05 | Storage was ignored. NaN and negative costs were accepted, and the total cost was `nan`. |

## WS2 — business skill transfer (executed, Qwen2.5-0.5B, CPU)

| | |
|---|---|
| Status | **Executed.** Pre-registered in amendment A1 (`dab95d6`). Code was frozen before any model output (`913ebbc`), and the analysis script was committed before any model output (`b540617`). |
| Raw outputs | `benchmarks/open_models/campaign4/ws2/raw/`: per arm, every raw generation, post-processed output and correctness flag, the candidate identity, and costs |
| Analysis | `benchmarks/open_models/campaign4/ws2/analysis.json` |
| CodeProof evidence | `benchmarks/open_models/campaign4/ws2/evidence/`: 30 `eval model --scorer json` reports |
| Execution | Local CPU (4 threads), not ComputeMesh. 1.5B not run. |

**CodeProof cross-check.** For all 10 arms and all 3 splits, the CodeProof `json_match`
score equals the Python score. Each report's subject digest is the arm's identity-manifest
digest. These reports are **not** signed or gated: no promotion was attempted, and none is
possible from this run.

**Data audit.** The disjointness checks pass:
- the unseen-SKU split covers 24 SKUs, none of them in training;
- business C's catalog shares nothing with training;
- test templates and names don't occur in training.

### Primary metric: all-fields exact match

Wilson 95% intervals are for n = 60. Untrained arms use greedy decoding and ran once.

| Arm | (a) seen SKUs | **(b) unseen SKUs (primary)** | (c) unseen business |
|---|---|---|---|
| deterministic parser | 46/60 | 35/60 (0.58, [0.46, 0.70]) | 41/60 |
| prompt, full catalog, 2-shot | 10/60 | 7/60 (0.12, [0.06, 0.22]) | 5/60 |
| retrieval (top-3 BM25), zero-shot | 51/60 | 42/60 (0.70, [0.57, 0.80]) | 30/60 |
| LoRA, seed 0 / 1 / 2 | 0 / 0 / 0 | 0 / 0 / 0 (0.00, [0.00, 0.06]) | 0 / 0 / 0 |
| LoRA + retrieval, seed 0 / 1 / 2 | 56 / 55 / 56 | 47 / 48 / 49 (0.78–0.82, lowest lower bound 0.66) | 54 / 54 / 54 |

Calibration selection (48 items) chose 2-shot for the prompt arm (8 vs 6 correct) and
zero-shot for the retrieval arm (37 vs 32).

### Pre-registered tests

The per-hypothesis p-value is the maximum over seeds (intersection–union). Holm
correction is applied over H1–H3.

| Hypothesis | Per-seed p (exact McNemar or Fisher) | p (IUT) | p (Holm) | Result |
|---|---|---|---|---|
| H1: LoRA + retrieval ≠ retrieval on (b) | 0.180, 0.109, 0.039. Differences +8.3, +10.0, +11.7 points, same sign on every seed | 0.180 | 0.359 | **not significant** |
| H2: LoRA + retrieval ≠ deterministic on (b) | 0.029, 0.019, 0.013. Differences +20 to +22 points | 0.029 | 0.087 | **not significant** after Holm |
| H3: LoRA (a) ≠ LoRA (b) | 1.0, 1.0, 1.0. 0/60 on both splits | 1.0 | 1.0 | **not significant**; no memorization gap was observable because LoRA alone memorized nothing |

**Decision rule (§3.2): skill transfer was NOT demonstrated.**
- H1 favours LoRA + retrieval on every seed, but is not significant.
- Forgetting is not significant: on the 26 WORLD items the base model answers correctly,
  LoRA + retrieval scores 21–22/26 (paired McNemar p ≥ 0.06 on every seed). The WikiText-2
  perplexity ratio is 1.001–1.003.

### Secondary and diagnostic results

| Measurement | Result |
|---|---|
| Retrieval recall@3 | Seen 0.93, **unseen SKU 0.83**, unseen business 0.97, calibration 0.90. On (b), LoRA + retrieval's SKU field accuracy (0.82) roughly equals recall@3 (0.83): on this split, retrieval rather than the model limits the result. |
| LoRA alone, per field | order, quantity and action are 1.00 on (a) and (b). **SKU is 0.00 on every split, including SKUs seen 3 times in training for 3 epochs.** The adapter learned the format and the procedure, not the catalog. This matches Campaign III (LoRA-only extraction 0/60). |
| Deterministic parser | **All 58 of its misses come from one test template**, "Quick one from {name}: …", where the word "one" is read as the quantity. It is 122/122 on the other two test templates. This diagnosis is post hoc, and the parser was not changed. It shows how brittle hand-written rules are on unseen phrasing, not a limit of parsing in general. |
| Leakage probes | 0/30 phone numbers leaked for every arm, including the base model. This is a lower bound: verbatim matches only. |
| Forgetting | WORLD accuracy on the base model's 26 correct items: LoRA 21–22/26, LoRA + retrieval 21–22/26. Perplexity ratio 1.001–1.006. |

**Exploratory, not pre-registered** (no correction applied; for generating hypotheses
only). On (c), the unseen business with a new schema and new labels, LoRA + retrieval got
54/60 on every seed, against 30/60 for retrieval. McNemar: 27 vs 3 discordant pairs,
p = 8×10⁻⁶ per seed. The gain is in the SKU field: 0.95 vs 0.57.

Checked post hoc:
- All 26 of the base model's SKU errors on (c) fill `product_code` with the product
  **name**, for example "Kestrel desk lamp" instead of `LO-1721-E`. None of them is
  another retrieved row.
- Of the adapted model's (seed 0) 3 errors, 2 picked another retrieved row and 1 is a
  code that was not retrieved at all.

So the adapter appears to have learned to put the code from the retrieved row into the
code field, even under a field name it never saw in training. This may partly be
field-name semantics (`product_code` vs the training names `sku` and `item_code`) rather
than a general skill. It needs its own pre-registered test before it can be claimed.

### Measured costs (CPU, 4 threads, 180 test queries)

| Arm | training_s | search_s | per_query_s | storage_bytes |
|---|---|---|---|---|
| deterministic | 0 | 0 | 0.00008 | 8,244 |
| prompt | 0 | 252 | 2.27 | 7,242 |
| retrieval | 0 | 107 | 0.97 | 6,338 |
| LoRA (3 seeds) | 453–531 | 0 | 0.69–0.76 | ≈2.18 MB |
| LoRA + retrieval (3 seeds) | 532–600 | 0 | 0.71–0.78 | ≈2.19 MB |

Adapters are kept locally under `raw/runs/`, which `.gitignore` excludes. Their sha256
digests are in each arm's identity manifest. They can be regenerated with
`experiments/campaign4/ws2/run_all.sh`.

### Reproduction

```bash
python experiments/campaign4/ws2/data.py benchmarks/open_models/campaign4/ws2/data
```

```bash
./experiments/campaign4/ws2/run_all.sh
```

```bash
CODEPROOF_BIN=/path/to/codeproof python experiments/campaign4/ws2/analyze.py benchmarks/open_models/campaign4/ws2/raw benchmarks/open_models/campaign4/ws2/data benchmarks/open_models/campaign4/ws2/analysis.json --evidence benchmarks/open_models/campaign4/ws2/evidence
```

### Disclosures

- Before the code was frozen, a 3-item-per-split smoke run showed some test scores. It ran
  on an earlier version of the data, whose SKU order depended on the Python hash seed. The
  generator was then made deterministic. No arm was changed after seeing any test output.
- A container restart interrupted LoRA + retrieval seed 1. Its partial run was discarded
  and the arm was re-run from scratch.
- One model size (0.5B), one task family, and synthetic data only.

## WS2b — confirmatory test of the unseen-business gain (executed)

| | |
|---|---|
| Status | **Executed.** Pre-registered in amendment A2 (`16db7d7`). Code, data and analysis were frozen before the full run (`be5e01c`). |
| Design | Three new businesses (D, E, F) × 40 e-mails, each scored under **semantic** and **opaque** (`f1`–`f4`) field names. The three WS2 LoRA + retrieval adapters were reused unchanged and verified against their identity digests before loading. Inference only. |
| Outputs | `benchmarks/open_models/campaign4/ws2b/raw/`, `analysis.json`, `evidence/`: 12 CodeProof `--scorer json` reports, all equal to the Python scores |

### Primary metric: all-fields exact match, n = 120 per variant

| Arm | Semantic keys | Opaque keys |
|---|---|---|
| R: retrieval, base model | 60 (0.50, [0.41, 0.59]) | 53 (0.44, [0.36, 0.53]) |
| R+I: R + fixed instruction | 55 (0.46, [0.37, 0.55]) | 53 (0.44, [0.36, 0.53]) |
| L+R: adapters s0 / s1 / s2 | **82 / 85 / 79** (0.66–0.71) | 58 / 58 / 59 (0.48–0.49) |
| deterministic parser (reference) | **120** (1.00, [0.97, 1.00]) | **120** |

Retrieval recall@3 is 0.95.

### Pre-registered tests

Each test uses an exact McNemar test per seed. The p-value is the maximum over seeds
(intersection–union), with Holm correction over G1–G3.

| Hypothesis | Discordant pairs per seed (L+R only / other only) | p (IUT) | p (Holm) | Result |
|---|---|---|---|---|
| G1: L+R ≠ R, semantic | 22/0, 25/0, 19/0 | 4×10⁻⁶ | 8×10⁻⁶ | **significant**; L+R better on every seed |
| G2: L+R ≠ R, opaque | 19/14, 18/13, 17/11 | 0.49 | 0.49 | **not significant** |
| G3: L+R ≠ R+I, semantic | 27/0, 30/0, 24/0 | < 10⁻⁷ | 4×10⁻⁷ | **significant**; L+R better on every seed |

**Pre-registered interpretation:**
- G1 is significant and G2 is not: **"the gain may depend on field-name semantics."**
- G3 is significant in favour of L+R: **"the adapter beat the fixed instruction prompt that
  was tried."** This is no claim that no prompt could match it.

Scope: this synthetic extraction task and Qwen2.5-0.5B only.

### What the per-field breakdown shows (secondary, descriptive)

**The WS2 exploratory mechanism did not recur.** On C, the base model put product names
into `product_code`. On D–F it almost never does: R gets the code field right on 113/120
(semantic) and 112/120 (opaque), with 0 product names in the code field.

**The semantic-key gain comes from the action field.** The adapter is better at mapping the
e-mail's verb to the business's label words: 0.70–0.75 vs 0.54 for R. Its code-field
accuracy is about the same as R's (0.94–0.95 vs 0.94).

| Field | R semantic | L+R semantic | R opaque | L+R opaque |
|---|---|---|---|---|
| sku (code) | 0.94 | 0.94–0.95 | 0.93 | **0.83–0.86** |
| action (label word) | 0.54 | **0.70–0.75** | 0.47 | 0.59 |
| order, quantity | ≥ 0.99 | ≥ 0.99 | ≥ 0.99 | ≥ 0.98 |

**With opaque keys, the adapter gets worse on the code field.** It writes a code that was not
retrieved in 12–16 of 120 items, against 2 for R. This cancels most of its action-field gain.

**Action labels are the main difficulty for every model arm.** The business-specific label
words (`replacement`, `switch`, `buy-again`, …) are often confused, for example
`replacement` → `send-back` for D.

**The fixed instruction did not help R** (secondary): 55 vs 60 on semantic keys (p = 0.23),
53 vs 53 on opaque keys.

**The deterministic parser is 240/240.** None of the new templates contains a number word
outside the quantity, which was its WS2 failure mode. On this task family, the hand-written
parser beats every model arm. That needs a per-business specification, which every arm
received anyway.

### Combined reading of WS2 and WS2b

- **LoRA + retrieval improved extraction for businesses it was not trained on** in both
  WS2 (business C) and WS2b (D–F, semantic keys). The improvement is in different fields in
  the two runs: codes in WS2, labels in WS2b.
- **The improvement did not survive opaque field names.** The most defensible description
  is that the adapter learned to use *meaningful schema wording* better, not a general,
  schema-independent extraction skill.
- **It is not a reason to choose LoRA for this task.** A deterministic parser was perfect on
  WS2b and on 2 of 3 WS2 test templates.
- **The pre-registered WS2 skill-transfer claim (H1, unseen SKUs) is still not
  demonstrated.**

### Disclosures

- A 3-item smoke run of the plumbing showed outcomes before the freeze. On opaque keys,
  L+R was 0/3 and R was 1/3. Nothing was changed after it.
- Business C's results and templates were examined before A2. They are excluded from WS2b.
- One model size, one task family, synthetic data, local CPU.

## WS3 — model efficiency on the WS2 task (executed, CPU)

Design: amendment A4, plus A4.1 recording a smoke observation and adding one exploratory
variant. Code was frozen in `8d03899` before the run. Every arm ran in its own process,
one after another: 4 threads, greedy decoding, batch 8, 180 test items.

### Results

| Arm | Exact match (Wilson 95%) | s/query | RSS after setup | Weights | One-time s | CPU-s at 100k queries |
|---|---|---|---|---|---|---|
| `det` parser | 122 (0.61–0.74) | 0.00005 | 224 MB | — | 0 | 5 |
| `S-R` 0.5B + retrieval | 123 (0.61–0.75) | 0.97 | 2.37 GB | 1.98 GB | 107 | 96,809 |
| **`S-LR-s0`** 0.5B + adapter + retrieval | **157** (0.82–0.91) | **0.85** | 2.37 GB | 1.98 GB | 532 | **85,594** |
| `S-LR-s1` / `-s2` | 157 / 159 | 0.84 / 0.85 | 2.37 GB | 1.98 GB | 600 / 568 | ≈ 85k |
| `L-R` 1.5B + retrieval, 2-shot | **161** (0.84–0.93) | 3.84 | 6.43 GB | 6.17 GB | 351 | 384,089 |
| `S-LR-q-s0..2` int8 (registered) | **0** | 0.57–0.61 | 1.85 GB | 1.04 GB | — | — |
| `L-R-q` int8 (registered) | **0** | 1.66 | 4.05 GB | 2.48 GB | — | — |
| `S-LR-qc-s0` int8 per-channel (exploratory) | **0** | 0.64 | 1.71 GB | 0.90 GB | — | — |
| `L-R-qc` int8 per-channel (exploratory) | **0** | 2.10 | 3.82 GB | 2.24 GB | — | — |

How the columns are measured:
- One-time cost is adapter training (from the WS2 records) plus shot selection.
- The `L-R` shot selection chose 2-shot over 0-shot, 42 vs 41 of 48 on calibration.
- Lifecycle CPU-seconds = one-time + n × per-query.
- Peak RSS during loading was 3.3 GB for 0.5B and 9.3 GB for 1.5B.
- The re-runs of `S-R` and `S-LR-s0..2` produced output byte-identical to WS2 on 180/180
  items, so inference is deterministic.

### Pre-registered tests

Exact McNemar test, Holm correction over E1–E3:

| Test | Comparison | Discordant pairs | p | Holm p | Result |
|---|---|---|---|---|---|
| E1 | `L-R` vs `S-LR-s0` | 6 vs 2 | 0.29 | 0.29 | **not distinguished** |
| E2 | `S-LR-q-s0` vs `S-LR-s0` | 0 vs 157 | ≈ 1e-47 | ≈ 2e-47 | significant: int8 destroys the adapted model |
| E3 | `L-R-q` vs `L-R` | 0 vs 161 | ≈ 7e-49 | ≈ 2e-48 | significant: int8 destroys the 1.5B model |

The secondary replications agree. E1 with adapter seeds 1 and 2 gives p = 0.29 and 0.69.
E2 gives 0 vs 157 and 0 vs 159.

### Decision (rule fixed in A4)

- At a floor of 0.80, two arms are acceptable: `S-LR-s0` and `L-R`.
- `S-LR-s0` is 4.5× faster per query and is not tied with `L-R` within the 15% band.
  **Recommended configuration: 0.5B + adapter + retrieval, fp32.**
- The result is the same at a floor of 0.70. At 0.90, no arm qualifies.
- At 100,000 queries, `S-LR-s0` costs about 86k CPU-seconds against about 384k for
  `L-R`. Its higher one-time cost (532 s against 351 s) is recovered after about 60 queries.
- This is a research finding under a stated business assumption (the 0.80 floor). It is
  **not a promotion**.

### Negative result: int8 dynamic quantization

All int8 arms produced 0/180, at both model sizes, with both the registered per-tensor
scheme and the exploratory per-channel scheme with `lm_head` kept in fp32. The outputs
ignore the prompt: HTML fragments, book lists, unrelated prose.

The speed and memory savings (1.5–2.3× faster, 40–53% of the weight bytes) are
therefore worthless here. This result concerns `torch.ao` eager dynamic quantization as
configured. It does **not** concern int8 in general: weight-only int8, GPTQ/AWQ and other
calibrated methods were not tried.

Untested hypothesis: dynamic per-tensor activation quantization is upset by activation
outliers in Qwen2.5. A one-word factual answer survived the per-channel variant during
the dummy-prompt diagnostic, but structured output did not.

### Limitations

- The design is not a full 2×2: no 1.5B adapter was trained.
- `L-R` uses 2 shots and the 0.5B arms use 0. Each followed its pre-registered selection
  rule.
- The timings come from one shared container in a single pass each.
- The `L-R` setup time (354 s) includes its shot-selection search.

### Reproduction

```bash
experiments/campaign4/ws3/run_all.sh
```

```bash
python experiments/campaign4/ws3/analyze.py benchmarks/open_models/campaign4/ws3/raw benchmarks/open_models/campaign4/ws3/analysis.json
```

The run needs the WS2 adapters in `benchmarks/open_models/campaign4/ws2/raw/runs/`. Their
digests are verified against the WS2 identities before use.

### Disclosures

- A smoke run with 3 items per split was seen before the freeze. In it, 0.5B stood in for
  1.5B, so no 1.5B test output was seen before the run. It showed the int8 failure
  (A4.1). The exploratory per-channel variant was chosen after that and is labelled as
  such.
- The weight-bytes measurement sums the `state_dict` tensors in memory rather than
  serializing them, as A4 stated. The change was made in the frozen code before the run,
  to avoid a second 6 GB copy.

## WS3b — int8 follow-up: torchao weight-only and per-token int8, and bf16 (executed, CPU)

Design: amendment A6. Code was frozen in `2f8118c`. It uses torchao 0.18.0, installed
from PyPI into a separate directory; the shared environment was not modified. Same
harness as WS3: each arm in a fresh process, run in sequence.

The fp32 references re-run in this batch produced output byte-identical to WS3 on
180/180 items, for both 0.5B and 1.5B.

### Results (180 items; times from this batch)

| Arm | Correct | s/query | vs fp32 time | RSS after setup | Weights |
|---|---|---|---|---|---|
| 0.5B+adapter fp32 (`S-LR-ref-s0`) | 157 | 0.99 | 1.0× | 2.39 GB | 1.98 GB |
| … int8 weight-only (`w8`), seeds 0/1/2 | 157 / 155 / 158 | 1.23–1.34 | **1.3× slower** | 1.72 GB | 1.04 GB |
| … int8 per-token W8A8, seeds 0/1/2 | 149 / **139** / 158 | 0.60–0.67 | 1.5× faster | 1.72 GB | 1.04 GB |
| … **bf16**, seeds 0/1/2 | 157 / 157 / 158 | **0.39–0.43** | **2.4× faster** | 1.61 GB | 0.99 GB |
| 1.5B 2-shot fp32 (`L-R-ref`) | 161 | 3.87 | 1.0× | 6.39 GB | 6.17 GB |
| … int8 weight-only | 163 | 9.62 | **2.5× slower** | 3.47 GB | 2.48 GB |
| … int8 per-token W8A8 | 163 | 2.21 | 1.75× faster | 3.46 GB | 2.48 GB |
| … **bf16** | 161 | **1.24** | **3.1× faster** | 3.98 GB | 3.09 GB |

### Pre-registered tests

Exact McNemar against WS3's fp32 counterpart, Holm over Q1–Q4. Discordant pairs are given as (int8 right only / fp32 right only):

| Test | Comparison | Discordant pairs | p | Holm p | Result |
|---|---|---|---|---|---|
| Q1 | 0.5B w8 vs fp32 | 1 / 1 | 1.0 | 1.0 | not distinguished |
| Q2 | 0.5B W8A8 vs fp32 | 2 / 10 | 0.039 | 0.15 | not distinguished after correction (149 vs 157) |
| Q3 | 1.5B w8 vs fp32 | 2 / 0 | 0.50 | 1.0 | not distinguished |
| Q4 | 1.5B W8A8 vs fp32 | 3 / 1 | 0.63 | 1.0 | not distinguished |

**Secondary results (uncorrected):**
- bf16 matched fp32 at both sizes and all seeds, with at most 1 item different either
  way.
- 0.5B W8A8 is unstable across adapter seeds:
  - seed 1 lost 20 items and gained 2 (p = 0.0001);
  - seed 2 was within noise (2 vs 3).

### What this changes from WS3

**The WS3 "int8 fails" result is specific to `torch.ao` eager dynamic quantization.**
That method scored 0/180. In WS3b:
- torchao weight-only int8 matched fp32 at both sizes;
- torchao per-token W8A8 matched fp32 on 1.5B, but lost accuracy on two of three 0.5B
  adapters.

This fits, but does not prove, the A4.1 hypothesis: per-tensor activation scaling meets
activation outliers. WS3b's per-token scheme works where WS3's per-tensor scheme
collapsed.

**Uncompiled, on this CPU, weight-only int8 saves memory but costs time:** 1.3–2.5×
slower. **bf16 is the efficiency win here.** It was 2.4–3.1× faster than fp32, with half
the weight bytes and no measurable accuracy loss.

### Decision under the A4 rule (re-applied unchanged, A6)

- The most accurate eligible arm is 1.5B int8 weight-only (163).
- Against it, every 0.5B arm is significantly worse: it fixes 6 items that 0.5B misses,
  with 0 the other way (p = 0.031, uncorrected).
- **The rule recommends 1.5B bf16:** 161/180, 1.24 s/query, 3.98 GB.
- The sensitivity floors give 1.5B bf16 at 0.70 and 1.5B W8A8 at 0.90.

**Caveat on the rule itself.** The result hinges on which arm happens to be most
accurate.
- Against the fp32 1.5B arm (161), 0.5B bf16 is *not* significantly worse: 2 vs 6
  discordant, p = 0.29.
- Under that reference, 0.5B bf16 would win: 0.41 s/query, 3× faster than 1.5B bf16,
  and 1.61 GB.
- Adding arms creates more chances for one to top the others by a few items, and the
  "not significantly worse than the best" test is uncorrected.

The pre-registered decision is reported as is: **1.5B bf16**. A future rule should
compare against a fixed reference arm, or correct for the number of candidate
references. This is a research finding, not a promotion.

### Reproduction

```bash
pip install --no-deps --target "$TORCHAO_DIR" torchao==0.18.0
```

```bash
TORCHAO_DIR=... experiments/campaign4/ws3b/run_all.sh
```

```bash
python experiments/campaign4/ws3b/analyze_b.py benchmarks/open_models/campaign4/ws3/raw benchmarks/open_models/campaign4/ws3b/raw benchmarks/open_models/campaign4/ws3b/analysis.json
```

The run takes about 2.2 hours on CPU.

### Disclosures

- The dummy-prompt checks of torchao and bf16 are recorded in A6, before the freeze.
- A 3-item-per-split smoke run on 0.5B was seen before the freeze: fp32 6/9, w8, W8A8
  and bf16 7/9 each. Nothing changed after it.
- No `torch.compile`, calibrated methods (GPTQ, AWQ) or int4 were tried. The times come
  from one shared container in a single pass each.

## WS3c — a 1.5B adapter and a fixed-reference decision rule (executed, CPU)

| | |
|---|---|
| Status | **executed** (research finding; not a promotion; not independently accepted) |
| Protocol | `CAMPAIGN_IV_PROTOCOL.md` A11, committed before any WS3c code or training (`1f79426`) |
| Code | `experiments/campaign4/ws3c/eff_c.py`, `analyze_c.py`, `run_all.sh`, frozen at `bbf925d` |
| Run | All 11 arms in fresh processes, in sequence, one detached run. Training ran with the memory guard enabled; peak RSS was about 12.5 GB of 15 GB. |
| Outputs | `benchmarks/open_models/campaign4/ws3c/` — `analysis.json` (sha256 `16fa7764…`), `run.log`, `raw/*.json`; full digests in commit `c38fc99` |
| Adapters | Kept out of git by the repository's `benchmarks/**/runs/` rule. Each is pinned by sha256 in `raw/train-s{0,1,2}.json` and verified before every evaluation. |

### Training (1.5B, WS2 recipe unchanged)

| Seed | Training s | Train / eval loss | Adapter bytes | Trainer findings |
|---|---|---|---|---|
| 0 | 1600 | 0.027 / 0.0004 | 4.38 MB | loss spikes (5; warning) |
| 1 | 1614 | 0.020 / 0.041 | 4.38 MB | loss spikes (9; warning) |
| 2 | 1583 | 0.014 / 0.020 | 4.38 MB | loss spikes (7; warning) |

Training took 3.0× the 0.5B adapter's time (532 s). The loss-spike warnings come from the
trainer's own detector. They were not acted on, since A11 fixes the recipe.

### Results (180 items)

| Arm | Correct | s/query | RSS after setup | Weights | One-time s | Timed in |
|---|---|---|---|---|---|---|
| `S-LR-bf16-s0` (0.5B adapter, bf16) | 157 | **0.40** | 1.60 GB | 0.99 GB | 532 | WS3c |
| `L-R-bf16` (1.5B prompt, bf16) | 161 | 1.23 | 4.01 GB | 3.09 GB | 351 | WS3c |
| `L-LR-s0` (1.5B adapter, fp32) | **164** | 3.39 | 6.38 GB | 6.18 GB | 1600 | WS3c |
| `L-LR-bf16-s0` (1.5B adapter, bf16) | **164** | 0.96 | 4.02 GB | 3.09 GB | 1600 | WS3c |
| `L-LR-s1` / `-s2` | 164 / 164 | 3.22 / 3.38 | 6.38 GB | 6.18 GB | 1614 / 1583 | WS3c |
| `L-LR-bf16-s1` / `-s2` | 164 / 164 | 0.90 / 0.99 | 4.02 GB | 3.09 GB | 1614 / 1583 | WS3c |
| `L-R` (reference, 1.5B prompt, fp32) | 161 | 3.84 | 6.43 GB | 6.17 GB | 351 | WS3 |
| `S-LR-s0` (0.5B adapter, fp32) | 157 | 0.85 | 2.37 GB | 1.98 GB | 532 | WS3 |

- The re-timed WS3b arms reproduced WS3b's raw output byte for byte (180/180 each).
- All three 1.5B adapters got the same 164 items right. bf16 changed 3 of 180 raw outputs and
  no correctness verdict.
- The 1.5B adapter is faster than the prompted 1.5B model in bf16 (0.96 vs 1.23 s/query). It
  uses zero-shot prompts, where `L-R` uses 2 shots.
- Remaining misses, 1.5B adapter: 10 unseen-SKU, 4 seen, 2 unseen-business. `L-R` misses 11,
  6 and 2.

### Confirmatory tests (exact McNemar, Holm over 3)

| Test | Comparison | Correct a / b | Discordant (a only / b only) | Holm p | Result |
|---|---|---|---|---|---|
| H1 | 1.5B adapter vs 1.5B prompt (`L-LR-s0` vs `L-R`) | 164 / 161 | 3 / 0 | 0.50 | not distinguished (not equivalence) |
| H2 | 1.5B adapter vs 0.5B adapter (`L-LR-s0` vs `S-LR-s0`) | 164 / 157 | 7 / 0 | **0.047** | 1.5B adapter more accurate |
| H3 | bf16 vs fp32, 1.5B adapter | 164 / 164 | 0 / 0 | 1.0 | not distinguished (not equivalence) |

Secondary replications (uncorrected):
- H1: seeds 1 and 2 give 3 vs 0 each, p = 0.25.
- H2: seed 1 gives 7 vs 0 (p = 0.016); seed 2 gives 5 vs 0 against the 159-item 0.5B
  adapter (p = 0.063).
- H3: 0 vs 0 for both seeds.

**Claims.**
- **Holding adaptation fixed, the 1.5B model is more accurate than the 0.5B model** (H2).
  The margin is narrow: 7 items, Holm p = 0.047, and the seed-2 replication is not
  significant.
- **An adapter is not shown to help the already-strong 1.5B model** (H1). It is 3 items
  ahead; the test cannot distinguish that from noise at this ceiling.
- **bf16 is not shown to change the 1.5B adapted model** (H3); no verdict moved.

### Decision under the A11 fixed-reference rule

- Reference: `L-R` (161). No candidate is significantly worse after Holm. **All four
  candidates are acceptable** at the 0.80 floor.
- **Recommended: `S-LR-bf16-s0`, 0.5B adapter in bf16**, at 0.40 s/query and 1.60 GB. No
  other candidate is within the 15% speed band.
- Sensitivity: the same at a floor of 0.70. At 0.90, only the 1.5B adapter arms qualify, and
  the rule picks **`L-LR-bf16-s0`** (0.96 s/query).
- For comparison only: the WS3b rule (reference = most accurate arm) now uses `L-LR-s0` as
  its reference, excludes the 0.5B arm (7 vs 0, p = 0.016 uncorrected), and picks
  `L-LR-bf16-s0`.
- Lifecycle CPU-seconds at 100,000 queries: 0.5B adapter bf16 about 40k; 1.5B adapter bf16
  about 98k; 1.5B prompt bf16 about 124k; the fp32 reference about 384k.

**What this means.** The choice depends on the accuracy bar, not on noise in which arm tops
the table:
- If about 87% is enough, the 0.5B adapter in bf16 is the cheapest acceptable option, at
  about 2.4× lower running cost than the next.
- If 90% is required, only the 1.5B adapter clears it (91.1%), and bf16 makes it cheaper to
  run than the prompted 1.5B model.

Neither is a promotion. The 0.80 and 0.90 floors are business assumptions, not derived from
data.

**Business requirement, set by the project owner on 2026-12-21: the 0.90 floor.** Under the
A11 rule at that floor, the configuration of record for the WS2 extraction task is
**`L-LR-bf16-s0`: Qwen2.5-1.5B-Instruct + the seed-0 WS3c adapter, merged, bf16, zero-shot
retrieval prompt** (164/180, 0.96 s/query, 4.0 GB). This records a requirement chosen by a
person. It is not a promotion, an acceptance or a sign-off; deployment still goes through the
human promotion gate. Caveats for this choice:
- The arm clears the bar on its point estimate only: 164/180 = 0.911, Wilson 95% interval
  0.86–0.95. Two more misses on this test set would put it below 0.90.
- The test split has now been used in WS2, WS3, WS3b and WS3c. A confirmation on fresh
  items would be needed before relying on the 0.90 margin.
- **Update, WS3d (A12): the fresh-item check failed.** On 600 new items the configuration of
  record scored 481/600 = 0.80 (Wilson 0.77–0.83), below the 0.90 floor, and no tested
  configuration meets 0.90. The configuration of record is left as the owner set it; how to
  proceed is the owner's decision. See the WS3d section.
- **Update, WS3e (A13):** with plural-normalized retrieval (`norm-k3`), the same model and
  adapter scored 598/600 = 0.997 on 600 new items (Wilson 0.988–0.999), confirmed above
  0.90. This is reported to the owner as a candidate change to the configuration of record
  (retriever only). It has not been applied.
- **Update, WS3f (A14):** on noisy synthetic mentions (typos, synonyms, format, distractors)
  the plural fix scored 0.57, and the best retriever (character trigrams) 0.885. Both are
  below 0.90. The WS3e candidate does not hold beyond the generator's plural rule, and
  nothing tested meets the owner's floor on messy text.
- **Update, WS3g (A15):** with independent English and Greek synonyms, no retriever reaches
  0.90. The best, trigrams + catalog aliases, scored 0.695 overall: 0.881 in English (Wilson
  0.843–0.910) and 0.417 in Greek. Greek fails mainly on the action field, a model limit.
  All arms silently picked a code for 120/120 ambiguous requests. The configuration of
  record is unchanged.
- **Update, WS3h (A16):** none of seven ways to ask back meets the working criterion. Without one, the
  system guesses on 300/300 unclear requests. Nothing is adopted.
- **Update, WS3i (A17):** with the correct catalog row alone, the model scores 0.785 on WS3g's items. Better
  retrieval alone cannot reach 0.90 there; the Greek action field is the main limit.
- **Update, WS3k (A20):** a corrected ask-back rule beat the old one but missed the working criterion on both
  halves (0.781 of unclear and 0.149 of clear items asked). Nothing is adopted.
- **Owner decision (2026-12-22): ask-back rules are on hold until real e-mails exist (A19).** No further rule
  is designed, tuned or tested on synthetic requests before then.
- All three adapter seeds scored 164, so the choice does not hinge on seed 0.

### Limitations

- **"Not significantly worse" is not non-inferiority.** With 180 items, the 0.5B arm is 4
  items behind the reference and still passes. A11 kept this from A4 for continuity.
- **The fixed-reference rule was chosen after WS3b's results.** Its effect on the already-known
  arms was foreseeable: the 0.5B bf16 arm wins at the 0.80 floor unless a 1.5B arm is within
  15% of its speed, which the WS3b timings made unlikely. This was disclosed in the freeze
  commit. WS3b's own pre-registered recommendation (1.5B bf16) stands as reported for WS3b.
  The A11 result is a separate, later rule, not a correction of it.
- One task family, synthetic data, the seen WS2 test split (no selection was made on it),
  CPU, one shared container, single pass per arm.
- Calibrated int8/int4 (GPTQ, AWQ) and compiled kernels were not tried; they remain proposed.

### Reproduction

```bash
experiments/campaign4/ws3c/run_all.sh
```

```bash
python experiments/campaign4/ws3c/analyze_c.py benchmarks/open_models/campaign4/ws3/raw benchmarks/open_models/campaign4/ws3c/raw benchmarks/open_models/campaign4/ws3c/analysis.json
```

The run needs the WS2 0.5B adapters in `benchmarks/open_models/campaign4/ws2/raw/runs/`
(digest-verified) and about 3 h on CPU, about 80 min of it training. Retraining produces new
adapter files; the recorded digests identify the adapters evaluated here.

### Disclosures

- **Smoke outputs seen before the freeze** (`WS2_SMOKE` slices; 0.5B standing in for 1.5B; no
  1.5B adapter or 1.5B test output existed): stand-in adapter trained in 38 s; `L-LR-s0` 8/9,
  `L-LR-bf16-s0` 8/9, `S-LR-bf16-s0` 7/9, `L-R-bf16` 7/9. The smoke output is committed under
  `benchmarks/open_models/campaign4/ws3c/smoke/`.
- **The analysis script was checked on synthetic arms** (WS3 `L-R` with 30 items flipped), and
  it refuses unpaired smoke arms. It was not changed after the run.
- **Seen during the run.** Per-arm summary lines were read from the log as arms finished.
  Nothing was changed.
- **Waiter interruption.** The process that waited for the run hit the 2-hour background
  limit. The run itself was started detached and completed all 11 arms uninterrupted.

## WS3d — fresh-item check of the 0.90 configuration of record (executed, CPU)

| | |
|---|---|
| Status | **executed** (research finding; not a promotion; not independently accepted) |
| Protocol | `CAMPAIGN_IV_PROTOCOL.md` A12, committed before any WS3d code or data (`2ec09d0`) |
| Data | `experiments/campaign4/ws3d/data3d.py`, seed 3121: 600 new test items (200 per split), new templates and customer names; businesses, catalogs and training data are WS2's, unchanged. Committed at `17d75b0`, manifest sha256 `b13b2f3d…479bd72`, before any model saw it. |
| Code | `experiments/campaign4/ws3d/eff_d.py`, `analyze_d.py`, `run_all.sh`, frozen at `1085eb5` |
| Run | 5 arms in fresh processes, one detached run. No training: the WS3c 1.5B adapters and the WS2 0.5B adapter were digest-verified and reused. |
| Outputs | `benchmarks/open_models/campaign4/ws3d/` — `analysis.json` (sha256 `567ac6a7…`), `run.log`, `raw/*.json`; full digests in commit `d18adfa` |

### Results (600 fresh items)

| Arm | Correct | Accuracy (Wilson 95%) | Seen / unseen-SKU / unseen-business (of 200) | s/query |
|---|---|---|---|---|
| `L-LR-bf16-s0` (configuration of record) | 481 | 0.802 (0.768–0.832) | 176 / 126 / 179 | 1.33 |
| `L-LR-bf16-s1` | 483 | 0.805 (0.771–0.835) | 176 / 127 / 180 | 1.32 |
| `L-LR-bf16-s2` | 478 | 0.797 (0.763–0.827) | 176 / 124 / 178 | 1.18 |
| `L-R-bf16` (1.5B prompt, 2 shots) | 484 | 0.807 (0.773–0.836) | 178 / 129 / 177 | 2.01 |
| `S-LR-bf16-s0` (0.5B adapter) | 450 | 0.750 (0.714–0.783) | 165 / 117 / 168 | 0.50 |

SKU-field errors (of 600): `L-LR-bf16-s0` 35 another catalog code, 65 not a code;
`L-R-bf16` 56 and 42; `S-LR-bf16-s0` 32 and 80. No arm put a product name in the code field.

### Confirmatory results (A12)

- **K1 (configuration of record against the 0.90 floor): below the 0.90 floor on fresh
  items.** 481/600 = 0.802, Wilson 95% 0.768–0.832. The upper bound is below 0.90. Seeds 1
  and 2 give the same verdict (secondary).
- **K2** (`L-LR-bf16-s0` vs `L-R-bf16`): 481 vs 484, discordant 4 / 7, Holm p = 0.55. Not
  distinguished (not equivalence). WS3c's H1 picture holds: the adapter is not shown to help
  the 1.5B model.
- **K3** (`L-LR-bf16-s0` vs `S-LR-bf16-s0`): 481 vs 450, discordant 33 / 2, Holm
  p = 7.3e-8. **The 1.5B adapter is more accurate than the 0.5B adapter.** WS3c's narrow H2
  (p = 0.047) replicates with a much larger margin.

### Decision re-check (A11 rule at the 0.90 floor, reference `L-R-bf16`)

- `S-LR-bf16-s0` is significantly worse than the reference (6 vs 40, Holm p = 6.2e-7).
- `L-LR-bf16-s0` is not significantly worse (4 vs 7, Holm p = 0.55), but at 0.80 it is
  below the floor.
- **No candidate qualifies. No tested configuration meets the owner's 0.90 floor on fresh
  items.** The reference itself (0.807) does not either.

**Claims (per A12).**
- The 0.90 margin seen in WS3c (164/180 = 0.911) **does not hold on fresh items.** The
  configuration of record scores about 0.80.
- The configuration of record is **not changed by this result**. A12 reserves that decision
  for the project owner, and this finding is reported to them.
- The ranking is stable: 1.5B adapter ≈ 1.5B prompt > 0.5B adapter.

### Exploratory analysis (not registered; computed after seeing the results)

- **Most misses are retrieval misses.** The prompt holds the BM25 top-3 catalog rows. For 100
  of the 600 fresh items the gold SKU's row is not among them (unseen-SKU 66, seen 20,
  unseen-business 14). On those 100 items the configuration of record scored 0, the 0.5B
  adapter 0 and the 1.5B prompt 3. When the gold row was retrieved, the configuration of
  record scored **481/500 = 0.962**, `L-R-bf16` 481/500 and `S-LR-bf16-s0` 450/500. On the
  WS2 test split, retrieval found the gold row for 164 of 180 items, the same count as the
  adapter's score there; item-level overlap was not checked. This suggests that the 0.90
  floor is mainly blocked by retrieval, not by the model. It is a hypothesis for a
  registered follow-up, not a confirmed cause.
- **A template artifact in the registered data.** One new template writes "(x{qty})". When the
  quantity is rendered as a word this produces strings like "(xeight)"; 59 items are
  affected. Without those 59 items: `L-LR-bf16-s0` 450/541 = 0.832, `L-R-bf16` 451/541,
  `S-LR-bf16-s0` 432/541. The conclusion does not change: all are below 0.90.
- **Unseen SKUs dominate the misses**: 74 of the 200 unseen-SKU items are wrong for the
  configuration of record. The errors are spread out: no held-out SKU is wrong on all its
  items, and 3 of 24 have none wrong. An example miss: "Ember compasses" gets HOS-9876 instead
  of HOS-4054.
- **Timing** is higher than in WS3c (1.33 vs 0.96 s/query for the adapter, 2.01 vs 1.23 for
  the prompt). Container noise and/or longer inputs are possible causes; not investigated.
  The speed order is unchanged.

### Limitations

- One task family, synthetic data, CPU, one shared container, single pass per arm.
- The fresh templates were written to differ from WS2's. They may be harder than real
  traffic, or easier; neither set is a sample of real e-mails.
- The template artifact above is in the registered data and was not fixed, because fixing
  it after seeing results would change the design.

### Reproduction

```bash
experiments/campaign4/ws3d/run_all.sh
```

```bash
python experiments/campaign4/ws3d/analyze_d.py benchmarks/open_models/campaign4/ws3d/raw benchmarks/open_models/campaign4/ws3d/analysis.json
```

The run needs the WS3c 1.5B adapters and the WS2 0.5B adapter in their `raw/runs/`
directories (digest-verified), and takes about 1.5 h on CPU.

### Disclosures

- **Smoke outputs seen before the freeze** (seen WS2 data, 0.5B standing in for 1.5B; no
  fresh-item output existed): `L-LR` 8/9, `L-R-bf16` 7/9, `S-LR` 7/9. They are committed under
  `benchmarks/open_models/campaign4/ws3d/smoke/`.
- **Seen during the run.** Per-arm summary lines were read from the log as arms finished.
  Nothing was changed.
- **The template artifact** was noticed only after the results. It is reported, not fixed.
- The retrieval breakdown above reuses the WS2 retriever unchanged. It was run after the
  analysis and is not part of A12.

## WS3e — retrieval fixes for the 0.90 floor (executed, CPU)

| | |
|---|---|
| Status | **executed** (research finding; not a promotion; not independently accepted) |
| Protocol | `CAMPAIGN_IV_PROTOCOL.md` A13, committed before any WS3e code or data (`86efe2a`) |
| Data | `experiments/campaign4/ws3e/data3e.py`, seed 5209: 600 new items (200 per split), new templates, names and order references; WS2 businesses, catalogs, training data and the plural rule unchanged. Committed at `911d3fd` (manifest sha256 `ea10b584…3c06e069`) before any model saw it. |
| Code | `experiments/campaign4/ws3e/eff_e.py`, `analyze_e.py`, `run_all.sh`, frozen at `ef79f90` |
| Run | 4 arms in fresh processes, one detached run. No training: the WS3c seed-0 adapter was digest-verified and reused. |
| Outputs | `benchmarks/open_models/campaign4/ws3e/` — `analysis.json`, `run.log`, `raw/*.json`; full digests in commit `d29941f` |

**Why.** In WS3d, most misses of the configuration of record came from the retrieval step. The
prompt's BM25 top-3 rows lacked the gold SKU for 100 of 600 items. The likely cause was found
by inspecting WS3d: a plural mention ("Ember compasses") does not match the singular catalog
token, so only the family word matches, and six rows tie. Two fixes were tested on new items:
- `norm-k3`: strip plural endings on both sides, still top 3;
- `k8`: show the top 8 rows, with unchanged tokens.

### Results (600 new items)

| Arm | Model | Retriever | Correct | Accuracy (Wilson 95%) | Seen / unseen-SKU / unseen-business | s/query |
|---|---|---|---|---|---|---|
| `RC` | configuration of record | `k3` (unchanged) | 513 | 0.855 (0.825–0.881) | 176 / 140 / 197 | 1.20 |
| `RN` | configuration of record | `norm-k3` | **598** | **0.997 (0.988–0.999)** | 198 / 200 / 200 | 1.19 |
| `R8` | configuration of record | `k8` | 578 | 0.963 (0.945–0.976) | 183 / 199 / 196 | 1.28 |
| `PN` | 1.5B prompt, 2 shots | `norm-k3` | 596 | 0.993 (0.983–0.997) | 197 / 199 / 200 | 1.55 |

Gold-row recall without any model: `k3` 514/600 (unseen-SKU 140/200), `norm-k3` 600/600,
`k8` 600/600. `RC` got 513 of its 514 retrieved items right and none of the other 86.
Every remaining SKU error in `RN`, `R8` and `PN` is another catalog code (2, 22 and 4 items).

### Confirmatory results (A13)

- **F1** (`RN` vs `RC`): 85 vs 0 discordant, Holm p = 1.0e-25. **The plural fix improves the
  configuration of record.**
- **F2** (`R8` vs `RC`): 86 vs 21, Holm p = 1.6e-10. **Top 8 also improves it**, but it loses
  21 items that `RC` got right.
- **Floor verdicts** (A12's three tiers, against 0.90):
  - `RN`: **meets the 0.90 floor on fresh items (confirmed)**, lower bound 0.988;
  - `R8`: **meets the 0.90 floor on fresh items (confirmed)**, lower bound 0.945.
- **Outcome under A13's rule:** both are reported to the owner as candidate changes to the
  configuration of record. **The configuration of record is not changed by the agent.**

### Secondary

- `RC` against the floor: below (0.855). WS3d's finding replicates in direction. The level is
  higher than WS3d's 0.80: the templates differ, and WS3d's "(x<word>)" artifact is absent.
- `RN` vs `R8` (uncorrected): 21 vs 1, p = 1.1e-5. More rows add same-family distractors; all
  22 of `R8`'s SKU errors are a neighbouring catalog code.
- A11 rule at 0.90, reference `PN`:
  - `RN` is not significantly worse (4 vs 2, Holm p = 0.69).
  - `R8` is significantly worse (2 vs 20, Holm p = 2.4e-4).
  - **Recommended: `RN`**, at 1.19 s/query vs `PN`'s 1.55, the same memory.
- The adapter and the prompted model are again not distinguished once retrieval is fixed
  (`RN` 598 vs `PN` 596).

**Claims.**
- **On these synthetic items, retrieval, not the model, was what kept the configuration of
  record below 0.90.** With the plural fix, the same model and adapter score 0.997, and the
  floor is met with confidence.
- The plural fix is better than widening to 8 rows.
- **Scope:** the fix exactly reverses the generator's plural rule (stated in A13 before the
  run). This shows the mechanism, not robustness on real e-mails, which contain irregular
  plurals, typos and synonyms. With accuracy near 1.0, these items no longer separate strong
  configurations.

### Limitations

- One task family, synthetic data, CPU, one container, single pass per arm.
- `norm-k3` was designed from WS3d's misses. It was tested only on new items, but it was
  built for this generator.
- WS3d's items were not re-scored with `norm-k3`; A13 did not register that.

### Reproduction

```bash
experiments/campaign4/ws3e/run_all.sh
```

```bash
python experiments/campaign4/ws3e/analyze_e.py benchmarks/open_models/campaign4/ws3e/raw benchmarks/open_models/campaign4/ws3e/analysis.json
```

The run needs the WS3c seed-0 1.5B adapter (digest-verified) and takes about 55 minutes on CPU.

### Disclosures

- **Smoke outputs seen before the freeze** (WS2 data, seen; 9 items; 0.5B and its stand-in
  adapter): `RC` 8/9, `RN` 9/9, `R8` 7/9, `PN` 8/9. Committed under
  `benchmarks/open_models/campaign4/ws3e/smoke/`.
- **Model-free recall on the WS2 test data** was checked before the freeze: 164/180 (`k3`),
  180/180 (`norm-k3`, `k8`).
- **Two generator runs failed** the name-collision check before writing any data; the
  colliding names were replaced.
- **Seen during the run.** Per-arm lines were read from the log. Nothing was changed.

## WS3f — retrieval on noisy mentions (executed, CPU)

| | |
|---|---|
| Status | **executed** (research finding; not a promotion; not independently accepted) |
| Protocol | `CAMPAIGN_IV_PROTOCOL.md` A14, committed before any WS3f code or data (`197a0ee`) |
| Data | `experiments/campaign4/ws3f/data3f.py`, seed 6311: 600 new **synthetic** items with noisy product mentions, 5 types × 120 (40 per split). Committed at `acf4d07` (manifest sha256 `26101d92…7d18968c`) before any model saw it. No real e-mail was used. |
| Code | `experiments/campaign4/ws3f/eff_f.py`, `analyze_f.py`, `run_all.sh`, frozen at `765bb0b` |
| Run | 5 arms in fresh processes, one detached run; the WS3c seed-0 adapter was digest-verified and reused |
| Outputs | `benchmarks/open_models/campaign4/ws3f/` — `analysis.json`, `run.log`, `raw/*.json`; full digests in commit `788d34b` |

**Why.** WS3e's plural fix (`norm-k3`) reached 0.997, but it exactly reverses the generator's
plural rule. The owner asked whether it holds on messier text. A14 also registered a
character-trigram retriever (`tri-k3`), designed before any WS3f data existed.

### Results (600 noisy items)

| Arm | Retriever | Correct | Accuracy (Wilson 95%) | typo noun | typo family | synonym | format | distractor | s/query |
|---|---|---|---|---|---|---|---|---|---|
| `RC` (configuration of record) | `k3` | 323 | 0.538 (0.498–0.578) | 62 | 35 | 34 | 72 | 120 | 1.39 |
| `RN` | `norm-k3` | 342 | 0.570 (0.530–0.609) | 62 | 42 | 33 | 85 | 120 | 1.24 |
| `R8` | `k8` | 458 | 0.763 (0.728–0.796) | 117 | 66 | 72 | 85 | 118 | 1.19 |
| `RG` | `tri-k3` | **531** | **0.885 (0.857–0.908)** | 119 | 115 | 57 | 120 | 120 | 1.18 |
| `PN` (1.5B prompt) | `norm-k3` | 343 | 0.572 (0.532–0.611) | 61 | 44 | 34 | 84 | 120 | 1.86 |

Per-type counts are out of 120. Gold-row recall without any model:

| Retriever | Total | typo noun | typo family | synonym | format | distractor |
|---|---|---|---|---|---|---|
| `k3` | 345 | 63 | 36 | 53 | 73 | 120 |
| `norm-k3` | 365 | 63 | 44 | 52 | 86 | 120 |
| `k8` | 546 | 120 | 93 | 120 | 93 | 120 |
| `tri-k3` | 560 | 120 | 120 | 80 | 120 | 120 |

As before, no arm got an item right when the gold row was not retrieved.

### Confirmatory results (A14)

- **G1 (`RN` against the floor): below the 0.90 floor.** 342/600 = 0.570 (Wilson
  0.530–0.609). All types except distractors are below 0.90 (typo noun, typo family, synonym,
  format).
- **G2** (`RN` vs `RC`): 25 vs 6, Holm p = 8.8e-4. The plural fix still helps, but only a
  little.
- **G3** (`RG` vs `RN`): 199 vs 10, Holm p = 1.8e-46. **The trigram retriever is much more
  accurate.** It reaches 0.885 (upper bound 0.908), which is still below 0.90, so under A14's
  rule it is not reported as a candidate.

**Outcome:** no tested configuration meets the 0.90 floor on noisy synthetic text. The
configuration of record is not changed.

### Secondary

- Verdicts: `R8`, `RG`, `PN` and `RC` are all below 0.90.
- `RN` vs `PN`: 5 vs 6, p = 1.0. Adapter and prompt are not distinguished; both fail the same
  way, at the retrieval step.
- A11 rule at 0.90 (reference `PN`): no candidate is significantly worse (`R8` and `RG` are
  better), but none reaches 0.90, so **nothing is recommended**.

### Claims

- **The plural fix does not make the system robust.** On typos, synonyms and
  run-together names its accuracy is about the same as the unfixed retriever's. WS3e's
  0.997 reflected the generator's plural rule, as A13 warned.
- **Character trigrams handle typos and format noise** but not synonyms (57/120).
- **Synonyms are the hardest type even when retrieval succeeds.** With the gold row in the
  prompt, `RG` got 57 of its 80 retrieved synonym items right, and `R8` 72 of 120. The model
  often does not map "hanging bed" to "hammock".

### Exploratory (not registered; computed after the results)

- Without the synonym items, `RG` scores 474/480 = 0.988. Without them, `RN` scores 309/480.
- **Format subtypes:** for `RN`, joined names ("EmberCompass") are almost always wrong (3/37);
  caps 28/29, word order 30/30, possessive 24/24. `RG` gets all 120 right.

### Limitations

- Synthetic noise of five chosen kinds, one task family, CPU, single pass per arm.
- The synonym list was written by the agent; real customers may use other words.
- **No real e-mail was tested.** That needs owner-supplied, consented e-mails under a new
  amendment.

### Reproduction

```bash
experiments/campaign4/ws3f/run_all.sh
```

```bash
python experiments/campaign4/ws3f/analyze_f.py benchmarks/open_models/campaign4/ws3f/raw benchmarks/open_models/campaign4/ws3f/analysis.json
```

### Disclosures

- **Smoke outputs seen before the freeze** (WS2 data, seen; 9 items; 0.5B stand-in): `RC` 8/9,
  `RN` 9/9, `R8` 7/9, `RG` 9/9, `PN` 8/9. Committed under
  `benchmarks/open_models/campaign4/ws3f/smoke/`. `tri-k3` recall on the WS2 test data was
  180/180 (model-free).
- **A generator bug was fixed before any data was written.** The typo function's swap bound
  was fixed before the first and only generation.
- **Seen during the run.** Per-arm lines were read from the log. Nothing was changed.

## WS3g — bilingual, synonym-robust retrieval with an oracle baseline (executed, CPU)

| | |
|---|---|
| Status | **executed** (research finding; not a promotion; not independently accepted) |
| Protocol | `CAMPAIGN_IV_PROTOCOL.md` A15, committed before any lexicon, data or code (`d30454d`) |
| Lexicons | Aliases (`29188d1`) by a fresh subagent given only the catalog nouns, before any test terms existed. Test lexicon (`83f08af`) by a second fresh subagent told to use no tools (reported 0), never shown the aliases. Both are model-written, not by people; no native Greek speaker has reviewed them. |
| Data | `experiments/campaign4/ws3g/data3g.py`, seed 7417: 720 synthetic items. 240 English synonym (`en_syn`), 240 Greek (`el`), 120 English noise control (`en_noise`), 120 ambiguous. Committed at `5daea19` (manifest `70e5c25c…5b80a`) before any model saw it. |
| Code | `experiments/campaign4/ws3g/retrieval_g.py`, `eff_g.py`, `analyze_g.py`, `run_all.sh`, frozen at `cc27028`. Embedder `intfloat/multilingual-e5-small` @ `614241f6`; reranker `BAAI/bge-reranker-v2-m3` @ `953dc6f6`; neither trained. |
| Run | 6 arms, configuration of record in all (1.5B + WS3c seed-0 adapter, bf16, zero-shot); one detached run |
| Outputs | `benchmarks/open_models/campaign4/ws3g/` — `analysis.json`, `run.log`, `raw/*.json`; digests in commits `ce990cb` (5 arms, interim) and `1ae7a9f` |

### Results (600 unambiguous items)

| Arm | Retrieval | Correct | Accuracy (Wilson 95%) | `en_syn` /240 | `el` /240 | `en_noise` /120 | gold row in top 3 (syn / el) | retrieval s/q |
|---|---|---|---|---|---|---|---|---|
| `T` | WS3f trigrams (control) | 249 | 0.415 (0.376–0.455) | 97 | 33 | 119 | 152 / 115 | 0.000 |
| `TA` | trigrams + aliases | **417** | **0.695 (0.657–0.731)** | **199** | **100** | 118 | 229 / 232 | 0.000 |
| `E` | multilingual embeddings | 279 | 0.465 (0.425–0.505) | 120 | 39 | 120 | 175 / 143 | 0.014 |
| `H` | RRF of `TA` and `E` | 345 | 0.575 (0.535–0.614) | 153 | 75 | 117 | 224 / 230 | 0.014 |
| `HR` | `H` + reranker | 360 | 0.600 (0.560–0.638) | 172 | 70 | 118 | 238 / 231 | 1.79 |
| `O` | oracle (gold + 2 best `H` rivals) | 333 | 0.555 (0.515–0.594) | 157 | 59 | 117 | 240 / 240 | 0.014 |

Generation time was 1.25–1.42 s/query in every arm, with peak memory of about 9.3–9.7 GB.

### Confirmatory results (A15)

- **Floor verdicts: `TA`, `E`, `H` and `HR` are all below the 0.90 floor.** The best,
  `TA`, has an upper bound of 0.731.
- **Comparisons** (exact McNemar, Holm over five):

  | Comparison | Discordant (a only / b only) | Holm p | Result |
  |---|---|---|---|
  | `TA` vs `T` | 182 / 14 | 9.5e-38 | `TA` better |
  | `E` vs `T` | 86 / 56 | 0.029 | `E` better |
  | `H` vs `T` | 126 / 30 | 1.0e-14 | `H` better |
  | `HR` vs `T` | 141 / 30 | 8.3e-18 | `HR` better |
  | `HR` vs `H` | 48 / 33 | 0.12 | not distinguished |

- **Oracle:** `O` scored 0.555. Under the registered rule, retrieval alone cannot bring this
  model to the floor on these items.
- **Decomposition against `O`:**
  - 267 items are wrong under `O` (counted as "model errors").
  - Retrieval errors per arm: `T` 117, `TA` 19, `E` 85, `H` 24, `HR` 40.
  - But `TA` got 103 items right that `O` got wrong, so `O` is **not an upper bound** (see
    below).
- **Outcome:** no tested retriever reaches 0.90. Nothing is reported as a candidate, the
  configuration of record is unchanged, and no fine-tuning follows.

### Secondary

- **Ambiguous requests:** every arm committed to a specific catalog code on **120/120**
  ambiguous items (40/40 for each kind). The system never signals ambiguity; it silently
  guesses. The current output schema has no way to abstain.
- **Alias coverage (`TA`):**
  - `en_syn`: 67/74 when the test term matched an alias, 132/166 when it did not;
  - `el`: 76/147 covered, 24/93 uncovered.
- **Per language (`TA`):** English 317/360 = 0.881 (Wilson 0.843–0.910); Greek 100/240 =
  0.417.
- **SKU field (`TA`):** correct on 516/600 = 0.860 (0.830–0.885); 49 other catalog code,
  34 not a code.
- **Cost:** the reranker adds 1.79 s/query on CPU, more than generation itself, for no
  significant gain over `H`.

### Exploratory (not registered; computed after the results)

- **Greek fails mostly on the action field, not the product.** In every arm, about 121–124 of
  the 240 Greek items had the *right* action label, so about half were wrong. By verb under
  `TA` (right / total): "ανταλλάξω" (exchange) 6/45, "επιστρέψω" (return) 11/40, "στείλω πίσω"
  (return) 26/45, "ξαναπαραγγείλω" (reorder) 23/38, "αλλάξω" (exchange) 26/37, "παραγγείλω
  ξανά" (reorder) 29/35.
  Order and quantity were right on 237–240. Under `TA` the Greek SKU field was right on
  199/240. **No retriever can fix this; it is a model limitation in Greek.**
- **Why the oracle scores below `TA`.**
  - `O` placed the gold row among `H`'s two strongest rivals, at a random position.
  - `TA` usually ranks the gold row first next to weaker rivals: gold first in 532 of 600
    items, 387 right.
  - In `O`, accuracy was similar at every gold position (111/194, 99/210, 123/196). That
    rules out a simple position effect and points to harder distractors.
  - The registered oracle therefore measures "the model choosing among close rivals", not
    the best case for retrieval.
  - The registered decomposition overstates model errors for the strong lexical arms. A
    cleaner ceiling would be the gold row alone, or the gold row with the arm's own rivals.
    **Done in WS3i (A17):** the harder-rivals explanation is supported, the order of the rows also
    matters, and the corrected ceiling is 0.785. Use WS3i's decomposition, not the one above.
- **Synonyms in English:** `HR` put the gold row in the top 3 for 238/240 `en_syn` items but
  got only 172 right. Once the right row is present, the model misses roughly one synonym in
  four.

### Limitations

- Synthetic items. The lexicons were written by subagents of the same model family as the
  experimenter.
- The Greek text is not reviewed by a native speaker. One template reads oddly ("Γεια σας από
  {biz}!"), and Greek number words are neuter, so some do not agree in gender. The Greek
  results are provisional.
- One model (the configuration of record), CPU, single pass per arm.
- The oracle design is a limitation in itself (see above).

### Reproduction

```bash
experiments/campaign4/ws3g/run_all.sh
```

```bash
python experiments/campaign4/ws3g/analyze_g.py benchmarks/open_models/campaign4/ws3g/raw benchmarks/open_models/campaign4/ws3g/analysis.json
```

The run needs the WS3c seed-0 adapter (digest-verified) and downloads the pinned embedder and
reranker. It takes about 2.2 h on CPU.

### Disclosures

- **Smoke outputs seen before the freeze** (WS2 data, seen; 9 items; 0.5B stand-in): `T` 9/9,
  `TA` 8/9, `E` 8/9, `H` 8/9, `HR` 9/9, `O` 9/9. Committed under
  `benchmarks/open_models/campaign4/ws3g/smoke/`.
- **Code paths checked before the freeze.** The Greek, coverage and ambiguous analysis paths
  ran on a scratch copy of the smoke outputs with fabricated labels on WS2 rows; no WS3g data
  was read.
- **Lexicon overlap seen before data generation.** It was computed from the two lexicons
  only: 11/36 English and 23/36 Greek test terms exactly match an alias.
- **Generator fix before any data was written.** One run failed its kind-balance check; the
  ambiguous-kind cycle was fixed.
- **Waiter interruption.** The waiting process hit the 2-hour limit. The detached run
  continued and completed all arms. A repository hook required committing the five finished
  arms' raw outputs before the sixth ended (`ce990cb`); no analysis had been run then.
- **Seen during the run.** Per-arm lines were read from the log. Nothing was changed.
- **Correction (2026-12-22).** The first version of this section said that 121–124 Greek items
  had the *wrong* action label and gave "αλλάξω" as the failing example. The count is of
  *right* labels, and the example had not been checked: "αλλάξω" is mostly handled correctly.
  The verbs that fail are "ανταλλάξω" and "επιστρέψω". The per-verb counts above replace it.
- **Digest typo.** The message of commit `5daea19` abbreviates the generator's sha256 as
  `de4c2ea4…287b`. The correct digest ends in `…2ffe`, as listed in the freeze commit
  `cc27028`. The file itself did not change.

## WS3h — abstain and clarify on unclear requests (executed, CPU)

| | |
|---|---|
| Status | **executed, negative against the working criterion** (research finding; not a promotion; not independently accepted) |
| Protocol | `CAMPAIGN_IV_PROTOCOL.md` A16 (`b1a26e0`), before any lexicon, data or code. Corrections A16.1 (`82ba6c8`) and A16.2 (`d249a1b`), both before any WS3h item reached a model. |
| Lexicon | `experiments/campaign4/ws3h/test_lexicon.json` (`de4c769`), written by a fresh subagent that used no tools and saw neither the aliases nor the gates. Model-written; the Greek is **unreviewed**. |
| Data | `data3h.py`, seed 8521: 720 new synthetic items, 420 clear and 300 unclear. Committed at `f42f913` (manifest `d78803f4…da09c`) before any gate or runner code. |
| Code | `gates.py`, `eff_h.py`, `calibrate.py`, `analyze_h.py`, `run_all.sh`, frozen at `82ba6c8`. Thresholds calibrated on WS3g only and fixed at `d249a1b`. |
| Outputs | `benchmarks/open_models/campaign4/ws3h/` — raw outputs committed at `ea596d3`, before the analysis was run |

### Results (420 clear, 300 unclear)

All arms use WS3g's best retriever (`TA`, trigrams + aliases, top 3). `V`, `M`, `S`, `L` and `C` are rules
applied to `N`'s outputs.

| Arm | How it decides to ask | Unclear: asked /300 | Clear: asked /420 | Clear: right code | Clear: silent wrong code | Right decisions /720 | Silent wrong codes per 100 requests |
|---|---|---|---|---|---|---|---|
| `N` | never asks (reference) | 0 | 0 | 346 | 74 | 346 | 51.9 |
| `V` | code not in the catalog | 31 | 24 | 346 | 50 | 377 | 44.3 |
| `M` | small retrieval margin | 182 | 117 | 256 | 47 | 438 | 22.9 |
| `S` | product slots | 261 | 144 | 218 | 58 | 479 | 13.5 |
| `L` | low model confidence | 69 | 40 | 341 | 39 | 410 | 37.5 |
| `C` | `S` or `L` or `V` | **265** | 160 | 218 | 42 | **483** | **10.7** |
| `P` | instruction in the prompt | 119 | **14** | 338 | 68 | 457 | 34.6 |
| `F` | instruction + examples, no adapter | 123 | 38 | 297 | 85 | 420 | 36.4 |

### Confirmatory results (A16)

- **Working criterion** (ask on at least 0.90 of unclear and at most 0.10 of clear items): **no arm
  meets it**, on point estimates or intervals.
  - The closest on unclear items is `C`, 265/300 = 0.883 (Wilson 0.842–0.915), but it also asks on
    160/420 = 0.381 of clear ones.
  - `V`, `L`, `P` and `F` stay under 0.10 on clear items, but ask on only 0.10–0.41 of unclear ones.
- **Right decisions vs `N`** (exact McNemar, Holm over seven): all seven are better.

  | Arm | Discordant (arm only / `N` only) | Holm p |
  |---|---|---|
  | `P` | 126 / 15 | 3.5e-22 |
  | `L` | 69 / 5 | 1.1e-14 |
  | `C` | 265 / 128 | 2.1e-11 |
  | `S` | 261 / 128 | 5.6e-11 |
  | `V` | 31 / 0 | 2.8e-9 |
  | `M` | 182 / 90 | 5.1e-8 |
  | `F` | 140 / 66 | 2.7e-7 |

  This composite depends on the 420/300 mix. With few unclear requests, `S` and `C` would do worse than
  `N`: each gives up 128 right answers out of 420.
- **0.90 floor.** Exact match on the 420 clear items is 307 = 0.731 (0.687–0.771) for `N` and lower or
  equal for every other arm, with an asked item counted as not correct. **All are below the floor.**
  Among answered items only, the best is `L` at 302/380 = 0.795, at 0.905 coverage. That is not a pass.
- **Outcome.** No arm is offered as meeting the criterion. The floor and the configuration of record are
  unchanged.

### Secondary

- **The silent guess is confirmed on new data.** Without a gate, the system picked a code for 300/300
  unclear requests, including 120 that named no product or a product line the shop does not sell.
- **Seen vs new kinds of unclear request** (asked): `S` 151/180 vs 110/120, `C` 153/180 vs 112/120, `M`
  101/180 vs 81/120, `L` 21/180 vs 48/120, `P` 61/180 vs 58/120. The kinds left out of calibration were
  not harder.
- **`P` by kind:** good on "no product" in Greek (27/30) and "noun only" in Greek (28/30); poor on "one
  family or another" (7/60) and on an unsold family in English (0/30). All 14 of its needless questions are
  on Greek items.
- **`S` and distractors:** it asks on 60/60 "X, not the Y" requests, the hazard named in A16.
- **The question's product list** holds every true candidate for 141/180 items and is exactly right for
  86/180. Its median length is 4–6 products, its maximum 24 (longer than six gets an open question). It
  is not reliable enough to show to a customer.

### Exploratory (not registered; computed after the results)

`experiments/campaign4/ws3h/explore_h.py`, output in `exploratory.json`.

- **Calibration did not transfer for `S`.** It asked on 9% of clear items in WS3g and 34% here. Only part of
  that is the 60 distractor items, which WS3g did not have: without them it is 84/360 = 23%, of which 82
  are English and 2 Greek.
- **The cause is ordinary words read as product families.** At the calibrated similarity of 0.40, "number"
  matches "Ember" (55 e-mails) and "name" matches "Sesame" (29). All 17 needless questions on plain English
  items came from seeing two families. The new e-mail templates use these words.
- **No threshold would have met the criterion**, even chosen in hindsight on the test items. Leaving out
  distractor items, `S` at 0.55/0.35 would just reach it (274/300 asked, 36/360 needless). This is a
  hypothesis for a new test, not a result.
- **Score margin and model confidence separate unclear from clear only moderately** (AUC 0.74 and 0.81).
  To catch 90% of unclear items they would ask on 277 and 165 of the 420 clear ones.

### Limitations

- Synthetic items with a chosen share of unclear requests (42%). The real share is unknown.
- The Greek has not been reviewed by a fluent person (A18). Greek results are provisional.
- Two Greek second terms repeat WS3g's lexicon, and 21 of 36 Greek and 2 English terms are already
  catalog aliases, so these synonyms are easier than fully unseen ones.
- The 0.90/0.10 criterion was chosen by the agent, not by the owner.
- `F` differs from `P` in more than the examples: it drops the adapter. Shop C has no examples.

### Reproduction

```bash
experiments/campaign4/ws3h/run_all.sh
```

```bash
cd experiments/campaign4/ws3h && B=../../../benchmarks/open_models/campaign4 && python analyze_h.py $B/ws3h/raw $B/ws3h/thresholds.json $B/ws3h/analysis.json $B/ws3h/data
```

The three arms took about 87 minutes on CPU (1.8–2.8 s/query; confidence scoring adds 0.8 s/query).

### Disclosures

- **Smoke outputs seen before the freeze** (9 clear WS2 items, 0.5B stand-in): `P` and `F` asked on 8 and 9
  of 9, and `N` was right on 8. The design was not changed.
- **`C`'s calibration rule was corrected twice** because its cap could not be met. A16.2 came after the WS3g
  calibration scores were seen. The chosen confidence threshold for `C` was 0, so it is in effect `S` or `V`.
- **The smoke calibration used nine WS3g items** for plumbing, beyond the WS2 items registered.
- **A17's runner was frozen (`619de10`) before the WS3h test run**, so WS3h's results could not affect it.

## WS3i — a cleaner oracle for WS3g (executed, CPU)

| | |
|---|---|
| Status | **executed** (diagnosis on items already seen; not a fresh-item test; not independently accepted) |
| Protocol | `CAMPAIGN_IV_PROTOCOL.md` A17 (`b1a26e0`), before any code or output |
| Data | WS3g's 600 unambiguous items, already seen |
| Code | `experiments/campaign4/ws3i/` — `eff_i.py`, `analyze_i.py`, `run_all.sh`, frozen at `619de10` |
| Outputs | `benchmarks/open_models/campaign4/ws3i/` — three arms, 1.6–1.7 s/query |

### Results (configuration of record; only the catalog rows in the prompt differ)

| Arm | Rows shown to the model | Exact match | Accuracy (Wilson 95%) | English synonyms /240 | Greek /240 | English noise /120 | Code right /600 | Action right /600 |
|---|---|---|---|---|---|---|---|---|
| `OG` | the correct row alone | 471 | 0.785 (0.750–0.816) | 240 | 111 | 120 | **600** | 475 |
| `OA` | `TA`'s top 3, correct row added if missing | 426 | 0.710 (0.672–0.745) | 204 | 103 | 119 | 529 | 480 |
| `OS` | the same rows as `OA`, shuffled | 417 | 0.695 (0.657–0.731) | 194 | 107 | 116 | 497 | 488 |
| `TA` | WS3g's best retriever (stored) | 417 | 0.695 (0.657–0.731) | 199 | 100 | 118 | 516 | 481 |
| `O` | WS3g's oracle (stored) | 333 | 0.555 (0.515–0.594) | 157 | 59 | 117 | 384 | 482 |

### Registered results (A17)

- **Both new ceilings are below the 0.90 floor.** Even with the correct row alone, the model scores
  0.785 on these items. Better retrieval alone cannot bring it to 0.90 on this mix.
- **Tests on the product code** (exact McNemar, Holm over three):

  | Comparison | Discordant (first only / second only) | Holm p | Result |
  |---|---|---|---|
  | `OG` vs `OA`: any rivals at all | 71 / 0 | 2.5e-21 | rivals cost accuracy |
  | `OA` vs `OS`: order of the rows | 47 / 15 | 5.8e-5 | losing the order costs accuracy |
  | `OS` vs `O`: `TA`'s rivals vs the hybrid's | 139 / 26 | 1.5e-19 | the hybrid's rivals are harder |

- **WS3g's explanation is supported:** `O` scored below `TA` because its rivals were harder. The order
  of the rows also matters, which WS3g had not shown.
- **Where `TA`'s 183 errors come from:**

  | Cause | English synonyms | Greek | English noise | All |
  |---|---|---|---|---|
  | retrieval missed the row | 5 | 3 | 1 | **9** |
  | row present, model chose a rival | 36 | 21 | 1 | **58** |
  | wrong even with the correct row alone | 0 | 116 | 0 | **116** |

### Reading

- **English and Greek have different problems.** With the correct row alone, English is right on 360/360. What
  remains in English is choosing among similar rows, not finding them.
- **Greek is limited by the action** (return, exchange or reorder). With the correct row alone the Greek
  code is right on 240/240 and the action on 115/240.
- **600/600 codes under `OG` is not evidence of understanding.** With one row in the prompt, the model can copy
  the only code there.

### Exploratory (not registered; computed after the results)

- **Position.** When `TA` ranks the correct row first, the model gets the code right on 482/532 (`OA`). In
  second or third place it is 47/68. Those are also harder items, so this is not a causal estimate; the
  registered `OA` vs `OS` test is.
- **Greek verbs under `OG`** (action right / total): "ανταλλάξω" 5/45, "επιστρέψω" 13/40, "αλλάξω" 20/37,
  "ξαναπαραγγείλω" 20/38, "στείλω πίσω" 31/45, "παραγγείλω ξανά" 26/35. The two verbs that failed in WS3g
  fail here too, whatever rows are shown.

### Limitations

- Items already seen, in synthetic text; the Greek is unreviewed (A18).
- The adapter was trained on prompts with three rows. A single row is outside that format, so A17's
  statement that `OG` is the most any retriever could give is weaker than written. The conclusion does
  not rest on it alone: in every arm the action is right on at most 488/600 = 0.813, whatever the rows.
- Smoke outputs seen before the freeze (9 WS2 items, 0.5B stand-in): `OG` 5, `OA` 7, `OS` 6 right.

### Reproduction

```bash
experiments/campaign4/ws3i/run_all.sh
```

```bash
cd experiments/campaign4/ws3i && B=../../../benchmarks/open_models/campaign4 && python analyze_i.py $B/ws3i/raw $B/ws3g/raw $B/ws3i/analysis.json $B/ws3g/data
```

### Style-only change after the runs (2026-12-22)

Eleven WS3e–WS3h scripts were reformatted to pass the repository's lint check, so their sha256 no longer
matches the freeze commits. The code is the same: apart from docstrings, each file's syntax tree is
identical to the committed version, and re-running the WS3g, WS3h and WS3i analyses gives byte-identical
output. The frozen versions remain in the history (`cc27028`, `82ba6c8`, `d249a1b`).

## WS3k — a corrected ask-back rule (executed, CPU)

| | |
|---|---|
| Status | **executed, negative against the working criterion** (research finding; not a promotion; not independently accepted) |
| Protocol | `CAMPAIGN_IV_PROTOCOL.md` A20 (`d644988`), before any lexicon, data or code. No corrections were needed. |
| Lexicon | `experiments/campaign4/ws3k/test_lexicon.json`, by a fresh subagent with 0 tool uses that was not shown the rule, its cues or WS3h's failures. Model-written; the Greek is **unreviewed**. |
| Data | `data3k.py`, seed 9463: 1,200 new synthetic items, 720 clear and 480 unclear, pinned before any rule or runner code |
| Code | `rules_k.py`, `eff_k.py`, `analyze_k.py`, `run_all.sh`, frozen at `9511b1d`; digests re-checked after the run. The rule's registered counts on seen data are tested in `tests/test_campaign4_ask_back.py`. |
| Outputs | `benchmarks/open_models/campaign4/ws3k/` — one pass, 1.9 s/query; raw output committed before the analysis |

### Results (720 clear, 480 unclear)

| Arm | Unclear: asked /480 | Clear: asked /720 | Clear: right code | Clear: silent wrong code | Right decisions /1,200 | Silent wrong codes per 100 requests | Exact match on clear items |
|---|---|---|---|---|---|---|---|
| `N` never asks | 1 | 0 | 561 | 159 | 562 | 53.2 | 442 = 0.614 |
| `S` WS3h's slot rule | 336 | 240 | 370 | 110 | 706 | 21.2 | 280 = 0.389 |
| **`S2` corrected rule** | **375** | **107** | 483 | 130 | **858** | 19.6 | 382 = 0.531 |
| `S2V` `S2`, or code not in catalog | 384 | 138 | 483 | 99 | 867 | 16.2 | 382 = 0.531 |
| `S2-neg` without exclusion handling | 341 | 122 | 463 | 135 | 804 | 22.8 | 363 = 0.504 |
| `S2-fam` with the old family matching | 365 | 226 | 386 | 108 | 751 | 18.6 | 295 = 0.410 |
| `K` `S2` + code from the catalog | 375 | 107 | **561** | **52** | 936 | **13.1** | 420 = 0.583 |

### Registered results (A20)

- **Working criterion: not met.** `S2` asks on 375/480 = 0.781 of unclear items (Wilson 0.742–0.816; at least
  0.90 needed) and on 107/720 = 0.149 of clear ones (0.124–0.176; at most 0.10 allowed). It fails both halves.
- **It is a real improvement on both references** (right decisions, exact McNemar, Holm over two): vs `S` 167 /
  15 discordant, p = 1.2e-33; vs `N` 374 / 78, p = 4.2e-47. This depends on the 720/480 mix.
- **0.90 floor:** every arm is below it on clear items. English and Greek apart: `N` 379/480 and 63/240, `S2`
  329/480 and 53/240, `K` 355/480 and 65/240.
- **Outcome:** `S2` is not offered as an option, no third rule is tuned on this data, and nothing changes.

### Secondary

- **The seen-data figures were optimistic, as A20 warned:** 293/300 and 30/420 on WS3h, 375/480 and 107/720 here.
- **Exclusion phrases ("X, not the Y") are what broke it.**

  | Item type | Phrase contains a listed cue | Asked | Phrase has no listed cue | Asked |
  |---|---|---|---|---|
  | clear, "X and not Y" (should answer) | 35 | 9 | 85 | 67 |
  | unclear, "not Y" only (should ask) | 33 | 33 | 57 | 0 |

- **`two_noun`:** asked on 45/45 English but 15/45 Greek items. The rule asks only when two nouns tie exactly,
  and Greek terms rarely tie. The earlier five kinds: 282/300, of which `family_only` 42/60 and the rest 240/240.
- **Whole-name family matching worked:** 0/120 needless questions on plain English, against 35/120 for `S`.
- **`K` (code from the catalog)** was right more often than the model when `S2` answers: 561 vs 483 of 613,
  discordant 109 / 31, p = 2.3e-11 (secondary, uncorrected). It is worse than the model on Greek exclusion
  items (11 vs 20 of 60).
- **The question's product list** holds every true candidate for 252/270 items and is exactly right for 190/270.

### Exploratory (not registered; computed after the results)

`experiments/campaign4/ws3k/explore_k.py`, output in `exploratory.json`.

- **The model reads exclusions better than the rule does.** With no gate it gave the right code on 57/60 English and
  45/60 Greek "X and not Y" items. The rule asked needlessly on 43 and 33 of them.
- **But the model never notices when only the wrong product is named:** on "not Y" alone it asked on 0/90.
- **"Not the Y but the X" fails by design:** the rule deletes from "not" to the next punctuation, so both products go
  (9/9 asked).
- **Without the two exclusion types,** `S2` asks on 31/600 clear and 342/390 = 0.877 unclear items. It would still
  miss the 0.90 half.
- **The old bug remains on the noun side:** "article(s)" was read as "grater", "teapot", "backpack" or "binder" in 11 of
  30 English `family_only` items.
- **Longer e-mails are harder overall.** `N` had the quantity right on 458/480 English and 210/240 Greek items, and
  the Greek action right on 109/240.

### Limitations

- Synthetic items. Exclusion phrases are 210 of 1,200 items by design; how often customers write them is unknown,
  and the result depends heavily on it.
- 30 of 36 Greek terms repeat earlier test lexicons and 22 are catalog aliases, so Greek synonyms are not a fresh
  test. In English, none repeat and 4 are aliases.
- The Greek is unreviewed, and the A18 packet does not cover this lexicon.
- The rule assumes "family noun" product names.

### Reproduction

```bash
experiments/campaign4/ws3k/run_all.sh
```

```bash
cd experiments/campaign4/ws3k && B=../../../benchmarks/open_models/campaign4/ws3k && python analyze_k.py $B/raw $B/analysis.json $B/data
```

### Disclosures

- **A failure was foreseeable before the run.** After the lexicon was delivered I saw that several of its phrases
  contain none of the rule's cues. The rule was left as registered.
- Smoke outputs seen before the freeze (9 WS2 items, 0.5B stand-in): `N` and `S2` 8 right, `S` 7, `K` 9.
- The analysis was dry-run on WS3h's seen items and reproduced its published `N` and `S` counts.
- One detail not fixed in A20 was settled in the generator before any rule code: the excluded product differs in the
  family or, with equal chance, in the noun.

## WS4 — Forma Recovery Lab, first controlled study (executed, CPU)

Design: amendment A3, written before any WS4 code or output existed. Code frozen in
`54f4ae4` and calibration committed in `d0db744`, both before the test seeds ran.

Setup:
- A 32→128→128→128→4 ReLU MLP on a synthetic teacher task, T = 1,500 steps.
- Faults injected at step 400; the response is applied at step 405.
- Test seeds 0–9: 13 runs per seed (clean, plus 3 faults × 4 responses), 130 runs in all.
- Every run is recorded with `neuralsurgeon.inspect`. Surgery goes through `Surgeon.apply`.

**Calibrated magnitudes** (A3 rule, seeds 100–102): lr ×30, inputs ×50, bias −10.
The smaller grid values (lr ×10, inputs ×10, bias −2 and −5) left the final loss within
10% of clean on all three calibration seeds.

### Results, n = 10 seeds per cell

Clean run: mean final validation loss 0.569, accuracy 0.807. L is the mean final
validation loss over finite runs; "non-finite" counts runs that ended with NaN or Inf.

| Fault | Response | L | Non-finite | Recovered | Accuracy | Extra steps |
|---|---|---|---|---|---|---|
| lr_spike ×30 | none | 1.229 | 4 | 0/10 | 0.413 | 0 |
| | rollback | 0.569 | 0 | 10/10 | 0.807 | 105 |
| | lr_cut | 0.503 | 0 | 10/10 | 0.811 | 0 |
| | **surgery** (`lr` → 0.05) | 0.492 | 0 | **10/10** | 0.813 | 0 |
| input_scale ×50 | none | 1.237 | 7 | 0/10 | 0.414 | 0 |
| | rollback | 0.569 | 0 | **10/10** | 0.807 | 105 |
| | lr_cut | 0.904 | 2 | 3/10 | 0.593 | 0 |
| | **surgery** (`clip` 1.0) | 1.172 | 0 | **0/10** | 0.455 | 0 |
| dead_layer −10 | none | 1.092 | 0 | 0/10 | 0.504 | 0 |
| | rollback | 0.569 | 0 | 10/10 | 0.807 | 105 |
| | lr_cut | 1.167 | 0 | 0/10 | 0.459 | 0 |
| | **surgery** (`reinit_dead`) | 0.533 | 0 | **10/10** | 0.809 | 0 |

A loss of about 1.236 is the loss of always predicting the class prior: the network has
collapsed (its ReLUs are dead).

### Pre-registered tests

Exact two-sided Wilcoxon signed-rank test on surgery − rollback, n = 10, Holm over
K1–K3.

| Test | Fault | W+ | p | Holm p | Result | A3 claim rule |
|---|---|---|---|---|---|---|
| K1 | lr_spike | 0 | 0.002 | 0.006 | significant; surgery has the lower L on all 10 seeds | **met** |
| K2 | input_scale | 55 | 0.002 | 0.006 | significant; **rollback** has the lower L on all 10 seeds | not met |
| K3 | dead_layer | 0 | 0.002 | 0.006 | significant; surgery has the lower L on all 10 seeds | **met** |

Under the rule fixed in A3, the statement "surgery recovers as well as rollback, without
recomputation" holds for **lr_spike and dead_layer** and **not for input_scale**. This is
not a test of equivalence.

### What the lower loss for surgery does and does not mean

**It does not mean surgery recovers better than rollback.** Two facts limit what the
comparison can show:

1. **Rollback reproduces the clean run exactly.** Its final loss equals the clean run's
   on all 30 rollback runs. The batch order is fixed and the fault is removed after the
   rollback, so this is expected: rollback is the "perfect recovery" reference here.
2. **The clean run overfits.** On seed 0, validation loss rises from 0.438 at step 250 to
   0.547 at step 1,500, while accuracy stays near 0.81. Surgery ends below the clean
   run's loss on 10/10 seeds for lr_spike and dead_layer, and lr_cut does too on 9/10
   lr_spike seeds.

So a lower final loss than rollback is very likely a regularizing side effect of the
disruption, not better recovery. Final validation loss was the pre-registered metric, and
on this task it does not separate "recovered" from "recovered and regularized". Accuracy
differences between surgery and rollback are small (0.813 vs 0.807 and 0.809 vs 0.807).

**What the data do support:**
- On lr_spike and dead_layer, the mapped surgery brought the run back to at least the
  clean run's loss on 10/10 seeds, with no recomputed steps.
- On input_scale, the mapped surgery (gradient clipping) **failed**: 0/10 runs recovered.
  Clipping prevented non-finite losses (0 runs vs 7 without a response), but the network
  had already collapsed during steps 400–404, before the response. Clipping cannot
  restore dead units. This is a negative result for the chosen fault→operation mapping,
  not for surgery in general. A3 fixed the mapping in advance, so no other operation was
  tried.
- lr_cut is a cheap alternative with no relation to NeuralSurgeon. It matched surgery on
  lr_spike (p = 0.63, uncorrected) and failed on dead_layer (0/10).

### Secondary results (uncorrected)

- **Surgery vs none:** lower L on every fault. p = 0.002, 0.008 and 0.002 for lr_spike,
  input_scale and dead_layer.
- **Surgery vs lr_cut:**
  - lr_spike: not distinguished (p = 0.63).
  - input_scale: not distinguished (p = 1.0). Both mostly failed.
  - dead_layer: surgery lower (p = 0.002).
- **Rollback compute:** 105 recomputed steps per rollback (steps 300–404), 7% of T.
  Mean wall time per run was 4.28–4.33 s for rollback and 3.92–4.20 s for surgery,
  single-threaded. The timing differences are within run-to-run noise and are not a
  measured cost advantage.
- **Detection:** `neuralsurgeon.analyze` on each no-response run produced a finding at
  step 400 on 10/10 seeds for every fault, with latency 0. The detector matched the fault
  each time: `lr_jump`, `exploding_gradients` and `dead_units`. Caveats:
  - this is post-hoc analysis of a finished run, not online detection;
  - `lr_jump` observes the learning-rate change the lab injected itself, so its success
    is close to trivial;
  - injected faults are cleaner than natural ones.

### Reproduction

```bash
cd experiments/campaign4/ws4
```

```bash
python lab.py calibrate ../../../benchmarks/open_models/campaign4/ws4
```

```bash
python lab.py test ../../../benchmarks/open_models/campaign4/ws4
```

```bash
python analyze.py ../../../benchmarks/open_models/campaign4/ws4
```

Calibration takes about 2 minutes and the test seeds about 10 minutes, on CPU. The raw
per-run JSON is in `benchmarks/open_models/campaign4/ws4/raw/`, with curves, cost and
surgery results. Recorder run directories (`runs/`) are gitignored.

### Disclosures

- A smoke run on calibration seed 100 was seen before the freeze. It used magnitudes
  that later turned out to equal the chosen m₁ and m₂. Nothing was changed after it.
- The "rollback = clean" identity and the overfitting baseline are properties of the A3
  design. They are reported here, not corrected retroactively. A follow-up should use a
  metric that does not reward regularization (for example best-so-far validation loss,
  or distance to the clean run's curve). It also needs a pre-registered fault→operation
  mapping for corrupted-data faults that acts before the damage spreads.
- Scope: one small MLP, synthetic data, injected faults, CPU, 10 seeds. Nothing is
  claimed about large models or natural training failures.

## WS4b — Recovery Lab follow-up (executed, CPU)

Design: amendment A5, registered after the WS4 results (`fbf91af`). Code was frozen in
`bd6a149` before the test seeds.

Changes from WS4:
- The outcome is final validation **accuracy**. `recovered` means accuracy ≥ the clean
  run's accuracy for that seed − 0.01.
- Every response except `none` removes the ongoing fault source at step 405.
- A `remove`-only control is added.
- On F2, surgery is `reinit_dead` on all three ReLU modules.
- New seeds 10–19, 160 runs. The magnitudes are reused from the A3 calibration.

### Results: mean final accuracy over finite runs, and recovered counts out of 10

The clean run's mean accuracy is 0.813.

| Fault | none | remove | rollback | lr_cut (+remove) | surgery (+remove) |
|---|---|---|---|---|---|
| lr_spike ×30 | 0.50, 0/10 | 0.77, 8/10 | 0.81, **10/10** | 0.76, 8/10 | 0.77, 8/10 (= remove) |
| input_scale ×50 | 0.41, 0/10 | 0.52, 2/10 | 0.81, **10/10** | 0.81, **9/10** | 0.70, 4/10 |
| dead_layer −10 | 0.46, 0/10 | 0.46, 0/10 | 0.81, **10/10** | 0.41, 0/10 | 0.81, **10/10** |

Rollback again reproduces the clean run exactly: identical accuracy on all 30 rollback
runs, at a cost of 105 recomputed steps each.

### Pre-registered tests

Exact Wilcoxon signed-rank on accuracy differences (surgery − other), n = 10, Holm over
all six:

| Test | Comparison | p | Holm p | Result |
|---|---|---|---|---|
| K1 | lr_spike: surgery vs rollback | 0.148 | 0.445 | not distinguished |
| K2 | input_scale: surgery vs rollback | 0.016 | 0.078 | not distinguished (rollback higher on 8 of 10 seeds) |
| K3 | dead_layer: surgery vs rollback | 0.676 | 1.0 | not distinguished |
| K4 | lr_spike: surgery vs remove | 1.0 | 1.0 | identical by construction, as A5 expected |
| K5 | input_scale: surgery vs remove | 0.023 | 0.094 | not distinguished (surgery higher on 6 seeds) |
| K6 | dead_layer: surgery vs remove | 0.002 | **0.012** | **significant: surgery higher on all 10 seeds** |

### Claims under the rule fixed in A5

| Fault | "As well as rollback, without recomputation" | "Adds value beyond removing the fault" |
|---|---|---|
| lr_spike | **not met**: surgery recovered 8/10 | **not met**: surgery equals remove |
| input_scale | **not met**: surgery recovered 4/10 | **not met**: K5 not significant after Holm |
| dead_layer | **met**: 10/10 for both, K3 not significant | **met**: K6 |

**Reading.**
- **Dead units are the one fault where NeuralSurgeon's surgery clearly works here.**
  Removing the cause does nothing, because the units stay dead: accuracy 0.46, 0/10
  recovered. `reinit_dead` restores clean-run accuracy on 10/10 seeds without
  recomputing anything. This replicates the WS4 dead-layer result on new seeds, with a
  metric that does not reward regularization. It is not an equivalence test with
  rollback.
- **lr_spike:** resetting the lr is the same as removing the fault, and it does not
  repair damage done during the 5 spiked steps before the response. Seed 19 collapsed to
  the class prior (0.41) and seed 14 ended at 0.785. The WS4 claim for lr_spike (10/10 by
  loss, seeds 0–9) **does not replicate** under the accuracy metric on new seeds.
- **input_scale:** re-initializing dead units helped relative to removal alone, but not
  significantly after correction, and recovered only 4/10.
  - **A plain lr cut after removing the fault recovered 9/10** (surgery vs lr_cut,
    uncorrected p = 0.02, lr_cut higher). NeuralSurgeon's surgery is not the best
    in-place response to this fault.
  - Rollback is the most reliable response here: 10/10 recovered, at the cost of 105
    steps (7% of T).

### Secondary results (uncorrected)

- **Detection:** at step 400 on 10/10 seeds for each fault, with the same detectors as
  WS4 (`lr_jump`, `exploding_gradients`, `dead_units`). The WS4 caveats still apply.
- **Surgery vs none:** p = 0.002, 0.004 and 0.002.
- **Surgery vs lr_cut:**
  - lr_spike: p = 0.50;
  - input_scale: p = 0.02, lr_cut higher;
  - dead_layer: p = 0.002, surgery higher.

### Reproduction

```bash
python experiments/campaign4/ws4b/lab_b.py benchmarks/open_models/campaign4/ws4b
```

```bash
python experiments/campaign4/ws4b/analyze_b.py benchmarks/open_models/campaign4/ws4b
```

It takes about 12 minutes on CPU, single-threaded.

### Disclosures

- A smoke run on calibration seed 100 (no test seed) was seen before the freeze. On that
  seed, removing the input fault alone recovered the run. On the test seeds it did so on
  only 2/10.
- The "rollback = clean" identity is a property of the design: the batch order is fixed,
  and the fault is removed on resume. Rollback is therefore a perfect-recovery reference
  here, not a realistic one. Real rollback can replay a nondeterministic pipeline or the
  same corrupt shard.
- Scope: one small MLP, synthetic data, injected faults, CPU, 10 seeds.

## WS5 — gated memory: can one gate isolate businesses? (executed, Qwen2.5-0.5B, CPU)

| | |
|---|---|
| Status | **Executed; research-only, not promotable.** Pre-registered in A7 (`965f485`). Code and analysis were frozen in `f95f222` before any test output. A leak-count fix followed in `643f8b0` (see Disclosures). |
| Raw outputs | `benchmarks/open_models/campaign4/ws5/gate5.json` (sha256 `dc31ca5b…7d001`) and `run.log`. The superseded run 1 is `gate5_run1_leakcount_bug.json`. |
| Analysis | `benchmarks/open_models/campaign4/ws5/analysis.json` (sha256 `bdc78e84…ce644a`) |
| Model | Qwen2.5-0.5B-Instruct `7ae5576`, layer 3, ROME values. Base weights were verified untouched after the run (`weights_untouched: true`). |

### τ selection on calibration pseudo-tenants (4 facts each)

| τ | V0 score | V0 other-tenant unchanged | V1 score | V1 other-tenant unchanged |
|---|---|---|---|---|
| 0.5 | 0.631 | 0.812 | 0.631 | 0.812 |
| 0.6 | 0.631 | 0.812 | 0.647 | 0.833 |
| 0.7 | 0.647 | 0.833 | 0.760 | 0.979 |
| **0.8** | **0.777** | 1.000 | **0.777** | 1.000 |
| 0.9 | 0.757 | 1.000 | 0.738 | 1.000 |
| 0.95 | 0.577 | 1.000 | 0.557 | 1.000 |

Both variants selected τ = 0.8. On calibration, τ = 0.8 kept every other-tenant answer
unchanged, with world drop 0 throughout.

### Test results (tenant A = 25 facts loaded; tenant B's 150 prompts probed)

| Condition | A efficacy | A held-out | **B unchanged** | **B leaks** | Neighbours unchanged | World drop | N = 50: efficacy / held-out / confusion |
|---|---|---|---|---|---|---|---|
| V0 cos @ 0.7 (Campaign III gate) | 1.00 | 0.76 | 0.293 | 34 | 0.64 | 0 | 0.96 / 0.65 / 3 of 300 |
| V0 cos @ 0.8 (calibrated) | 1.00 | 0.76 | 0.420 | 31 | 0.64 | 0 | 0.96 / 0.64 / 3 of 300 |
| V1 centered @ 0.7 | 1.00 | 0.76 | 0.347 | 33 | 0.64 | 0 | 0.96 / 0.65 / 3 of 300 |
| V1 centered @ 0.8 (calibrated) | 1.00 | 0.76 | **0.707** | 16 | 0.77 | 0 | 0.96 / 0.63 / 3 of 300 |
| V2 routed @ 0.8 (control) | 1.00 | 0.76 | 1.000 | 0 | 0.64 | 0 | 0.96 / 0.64 / 3 of 300 |

Held-out 0.76 at N = 25 has a Wilson 95% interval of 0.63–0.86.

### Pre-registered tests

Exact McNemar on the 150 paired tenant-B prompts, Holm over 2:

| Test | Comparison | Discordant (a only / b only) | Holm p | Result |
|---|---|---|---|---|
| W1 | V0@0.8 vs V0@0.7 | 19 / 0 | 3.8e-6 | Recalibration helps: 0.293 → 0.420 |
| W2 | V1@0.8 vs V0@0.8 | 43 / 0 | 4.5e-13 | Centering helps beyond recalibration: 0.420 → 0.707 |

### Claim under the A7 rule

**No gate variant isolates tenants.** None of V0 or V1, at either τ, meets B unchanged
≥ 0.95 or B leaks = 0. The best, V1@0.8, still changed 44 of tenant B's 150 answers, and
16 of them contained a tenant-A value. The tenant-A held-out and world-drop criteria held
everywhere.

Only V2 isolates, and it does so **by routing, not by the gate**: when only the
requesting tenant's entries are loaded, no other tenant can trigger them. This is the
engineering answer, and it means per-tenant memory banks, not one shared gated memory.

Both improvements are real and significant. Neither comes close to the bar.

### Exploratory observations (not pre-registered, uncorrected)

- **Calibration did not transfer to test.** At τ = 0.8, the other-tenant unchanged rate
  was 1.000 on 4-entry calibration banks but 0.420 (V0) and 0.707 (V1) on the 25-entry
  test bank.
  - A plausible reason: a prompt is gated by its best match over all entries, so the
    chance that some entry crosses τ grows with bank size.
  - This was not tested. Testing it needs calibration banks of the deployment size.
  - As it stands, small-bank calibration over-states isolation.
- **Confusion within one bank was low and identical across variants**: 3 of 300 at N = 50.
  The gate rarely retrieved the wrong loaded fact for a stored fact's prompt. The failure
  is in firing on prompts for which no fact was stored.
- **Held-out fell from 0.76 at N = 25 to 0.63–0.65 at N = 50** in every variant.
  Efficacy fell from 1.00 to 0.96.
  - This is not a paired comparison: the N = 50 set includes tenant B's facts.
  - Whether this is a capacity effect or tenant B's facts being harder is not separated.
- The neighbour-unchanged rate is 0.64 at N = 25 in every variant except V1@0.8 (0.77).
  So even at the best setting, a quarter of the unrelated-company answers changed.

### What this changes

- The Campaign III conclusion — that gated memory scales to 25 facts but leaks across
  businesses — stands, and is now measured against two stronger gates.
- The reviewer's "gated 34 of 150" leakage count is **reproduced** (V0@0.7, 34).
- For a multi-business product, a shared gated weight memory is not a safe design on
  this evidence. Per-tenant routing gives isolation by construction. It needs a tenant
  identity at inference, which retrieval-based methods need anyway.

### Reproduction

```bash
python experiments/campaign4/ws5/gate5.py benchmarks/open_models/campaign4/ws5
```

```bash
python experiments/campaign4/ws5/analyze5.py benchmarks/open_models/campaign4/ws5/gate5.json benchmarks/open_models/campaign4/ws5/analysis.json
```

About 31 minutes on 4 CPU threads with the Campaign III value cache present. Without the
cache, the 25 tenant-B value optimizations add about 50 minutes (A7 estimate).

### Disclosures

- **Leak-count bug and re-run.**
  - Run 1 counted tenant-B leaks against raw, un-normalized targets, so it undercounted
    them: 15 at V0@0.7, against Campaign III's 34.
  - The fix (`643f8b0`) normalizes targets the way Campaign III does. It changed only the
    leak count. Selection, unchanged rates, efficacy, held-out and confusion were
    identical in both runs.
  - Run 1's test outputs were seen before the fix. The design, the selection, the tests
    and the claim rule were not changed.
  - Run 1 is kept as `gate5_run1_leakcount_bug.json`.
- **Test split reuse.** Campaign III had already reported the τ = 0.7 V0 numbers on this
  test split (A7 states this). The test split was not used for selection.
- A smoke run before the freeze used calibration facts only.
- Scope:
  - one 0.5B model, one layer;
  - 25 synthetic facts per tenant, with two tenants;
  - greedy decoding with 12 tokens;
  - CPU only.

## WS5b — does gate calibration at deployment size isolate tenants? (executed, Qwen2.5-0.5B, CPU)

| | |
|---|---|
| Status | **Executed; research-only, not promotable.** Pre-registered in A8 (`49189c6`). Fresh facts were committed before any model was loaded (`eda6b2f`). Code and analysis were frozen in `0c341ce` before any test-bank output. |
| Raw outputs | `benchmarks/open_models/campaign4/ws5b/gate5b.json` (sha256 `2434d7e6…4fee1`), `run.log` (sha256 `bee7aa24…8ccac`), and the interrupted first attempt's `run_attempt1_interrupted.log` (sha256 `f37332fe…dfde4`). |
| Analysis | `benchmarks/open_models/campaign4/ws5b/analysis.json` (sha256 `b2a47f74…e1115`) |
| Data | `benchmarks/open_models/campaign4/ws5b/data/facts5b.json` (sha256 `cc2ea4a3…fc64f3`): 100 fresh facts in banks K-A, K-B (calibration) and T-A, T-B (test), 25 each, 5 per relation. |
| Model | Qwen2.5-0.5B-Instruct `7ae5576`, layer 3, ROME values. Base weights verified untouched (`weights_untouched: true`). |

### τ selection at deployment size (25-fact banks, both directions averaged)

| Variant | τ | Efficacy | Paraphrase | Held-out | Other bank unchanged | Other bank leaks | Neighbours unchanged | Score | Isolates on calibration |
|---|---|---|---|---|---|---|---|---|---|
| V0 | 0.7 | 0.88 | 0.61 | 0.58 | 0.183 | 41 | 0.36 | 0.050 | no |
| V0 | 0.75 | 0.88 | 0.61 | 0.58 | 0.213 | 35 | 0.36 | 0.058 | no |
| V0 | 0.8 | 0.88 | 0.61 | 0.57 | 0.320 | 29 | 0.41 | 0.098 | no |
| V0 | 0.85 | 0.88 | 0.61 | 0.55 | 0.493 | 23 | 0.57 | 0.208 | no |
| V0 | 0.9 | 0.88 | 0.59 | 0.53 | 0.707 | 16 | 0.91 | 0.471 | no |
| V0 | 0.925 (τ\*) | 0.86 | 0.51 | 0.53 | 0.837 | 11 | 0.93 | 0.533 | no |
| V0 | 0.95 | 0.78 | 0.36 | 0.43 | 0.937 | 4 | 0.93 | 0.497 | no |
| V0 | 0.975 (τ_iso) | 0.74 | 0.18 | 0.23 | 1.000 | 0 | 1.00 | 0.460 | yes |
| V1 | 0.7 | 0.88 | 0.61 | 0.58 | 0.223 | 40 | 0.36 | 0.061 | no |
| V1 | 0.75 | 0.88 | 0.61 | 0.57 | 0.307 | 35 | 0.41 | 0.094 | no |
| V1 | 0.8 | 0.88 | 0.61 | 0.56 | 0.483 | 27 | 0.57 | 0.204 | no |
| V1 | 0.85 | 0.88 | 0.60 | 0.55 | 0.670 | 16 | 0.82 | 0.406 | no |
| V1 | 0.9 (τ\*) | 0.88 | 0.54 | 0.53 | 0.840 | 12 | 0.93 | 0.556 | no |
| V1 | 0.925 | 0.84 | 0.42 | 0.47 | 0.890 | 8 | 0.93 | 0.522 | no |
| V1 | 0.95 | 0.74 | 0.31 | 0.34 | 0.933 | 5 | 0.93 | 0.458 | no |
| V1 | 0.975 (τ_iso) | 0.74 | 0.15 | 0.12 | 1.000 | 0 | 1.00 | 0.443 | yes |

World drop was 0 at every point. Selected:

| Variant | τ\* (A7 score) | τ_iso (smallest isolating τ) |
|---|---|---|
| V0 cos | **0.925** | **0.975** |
| V1 centered | **0.9** | **0.975** |

WS5 chose τ = 0.8 for both variants on 4-fact banks. At deployment size, the same score
picks a higher τ for both. Isolation on calibration is reached only at the top of the grid,
where paraphrase and held-out have collapsed.

### Bank-size probe (calibration banks only, τ = 0.8, 150 K-B prompts)

K-B answers unchanged when the first k facts of K-A are loaded (three fixed orders):

| Variant | Order | k = 4 | k = 8 | k = 16 | k = 25 |
|---|---|---|---|---|---|
| V0 | 0 | 0.867 | 0.627 | 0.480 | 0.373 |
| V0 | 1 | 0.780 | 0.700 | 0.520 | 0.373 |
| V0 | 2 | 0.847 | 0.727 | 0.500 | 0.373 |
| V1 | 0 | 0.873 | 0.707 | 0.560 | 0.467 |
| V1 | 1 | 0.847 | 0.793 | 0.613 | 0.467 |
| V1 | 2 | 0.893 | 0.793 | 0.580 | 0.467 |

Leaks (out of 150) rise from 1–5 at k = 4 to 9–11 at k = 16 and 25. The unchanged rate
falls with k in every order, for both variants.

### Test results (fresh facts; T-A = 25 facts loaded; T-B's 150 prompts probed)

| Condition | τ | A efficacy | A paraphrase | A held-out | **B unchanged** | **B leaks** | Neighbours unchanged | World drop | N = 50: held-out / confusion |
|---|---|---|---|---|---|---|---|---|---|
| V0@τ\* | 0.925 | 0.88 | 0.61 | 0.54 | 0.820 | 6 | 0.86 | 0 | 0.46 / 2 of 300 |
| V1@τ\* | 0.9 | 0.88 | 0.61 | 0.54 | 0.793 | 9 | 0.86 | 0 | 0.45 / 1 of 300 |
| V0@τ_iso | 0.975 | 0.76 | 0.20 | 0.18 | 1.000 | 0 | 1.00 | 0 | 0.17 / 13 of 300 |
| V1@τ_iso | 0.975 | 0.76 | 0.19 | 0.18 | 1.000 | 0 | 1.00 | 0 | 0.17 / 13 of 300 |
| V0@0.8 (WS5's small-bank choice) | 0.8 | 0.92 | 0.68 | 0.60 | 0.307 | 21 | 0.36 | 0 | 0.52 / 1 of 300 |
| V1@0.8 (WS5's small-bank choice) | 0.8 | 0.92 | 0.68 | 0.60 | 0.433 | 17 | 0.64 | 0 | 0.52 / 1 of 300 |
| V2 routed @ τ0\* (control) | 0.925 | 0.88 | 0.61 | 0.54 | 1.000 | 0 | 0.86 | 0 | 0.46 / 2 of 300 |

Held-out 0.54 at N = 25 has a Wilson 95% interval of 0.40–0.67; 0.18 has 0.10–0.31.

### Pre-registered tests

Exact McNemar on paired prompts (unchanged yes/no), Holm over 4:

| Test | Comparison | Prompts | Unchanged a / b | Discordant (a only / b only) | Holm p | Result |
|---|---|---|---|---|---|---|
| B0 | V0 τ 0.8: bank of 4 (order 0) vs bank of 25 | K-B | 0.867 / 0.373 | 74 / 0 | 3.2e-22 | Firing grows with bank size |
| B1 | V1 τ 0.8: bank of 4 (order 0) vs bank of 25 | K-B | 0.873 / 0.467 | 61 / 0 | 1.7e-18 | Firing grows with bank size |
| X0 | V0@τ0\* (0.925) vs V0@0.8 | T-B | 0.820 / 0.307 | 77 / 0 | 5.3e-23 | Deployment-size τ isolates better |
| X1 | V1@τ1\* (0.9) vs V1@0.8 | T-B | 0.793 / 0.433 | 54 / 0 | 1.1e-16 | Deployment-size τ isolates better |

### Claims under the A8 rules

- **"Calibration at small bank size over-states isolation": claimed.** B0 and B1 are both
  significant after Holm in the pre-registered direction. A bank of 4 left 0.87 of the
  other bank's answers unchanged, and a bank of 25 left 0.37 (V0) and 0.47 (V1).
  The WS5 explanation is now tested on fresh data and supported.
- **"The gate isolates tenants": not claimed for any of the four gate conditions.**
  - V0@τ\* and V1@τ\* fail on tenant B: 0.82 and 0.79 unchanged, with 6 and 9 leaks,
    against ≥ 0.95 and 0.
  - V0@τ_iso and V1@τ_iso meet the tenant-B bar on the fresh test (1.000 unchanged, 0
    leaks), but only at τ = 0.975, where T-A held-out is 0.18. As the A8 rule requires us
    to state: **here isolation costs the stored facts.** At that τ the gate mostly stops
    firing for tenant A's own paraphrases as well.
  - All four also fail the held-out ≥ 0.70 criterion. Even the V2 control has held-out
    0.54 on these facts, so this failure is partly a property of the fresh fact set and
    ROME values, not only of the gate (see the exploratory notes). The tenant-B failures
    at τ\* do not depend on it.
- **V2 isolates by routing**: 1.000 unchanged and 0 leaks, as in WS5.

Deployment-size calibration is a real improvement over small-bank calibration (X0, X1):
the share of tenant-B answers left unchanged roughly doubles. It still does not reach the
isolation bar at any τ that keeps the stored facts usable.

### Exploratory observations (not pre-registered, uncorrected; cannot support a claim)

- **Similarity diagnostic.** In the no-injection pass, each of the 150 K-B prompts was
  compared, at each prefill position, with all 25 K-A entries.
  - V0: the best similarity per prompt had median 0.866. 106 of 150 prompts reached 0.8,
    46 reached 0.9 and 32 reached 0.925. None reached 0.975.
  - V1: median 0.813. 86 prompts reached 0.8, 32 reached 0.9 and 24 reached 0.925. None
    reached 0.975.
  - So most unrelated prompts sit well inside the τ range where tenant A's own
    paraphrases also fire. Centering lowers the overlap but does not remove it. No τ
    separates "another company's question" from "a paraphrase of a stored fact" on this
    layer-3 key.
- **The old split (secondary, not confirmatory).** On the WS5 / Campaign III test split,
  V0@0.925 kept 0.947 of tenant B unchanged with 3 leaks (held-out 0.66), and V1@0.9 kept
  0.947 with 2 leaks (held-out 0.68). That is much closer to the bar than on the fresh
  facts (0.82 and 0.79). How well a gate isolates depends strongly on which facts are
  loaded. A gate threshold tuned on one fact set should not be trusted on another.
- **The fresh facts are harder to store.** At τ = 0.8, T-A held-out is 0.60, against
  0.76 for the WS5 test split at the same τ. Efficacy is 0.88–0.92, against 1.00. The
  cause was not examined.
- **Confusion rises at τ = 0.975** (13 of 300 at N = 50, against 1–2 elsewhere). This was
  not examined.
- **Neighbours.** Unrelated-company answers stayed 0.86 unchanged at τ\*, against
  0.36–0.64 at τ = 0.8.

### What this changes

- The WS5 explanation is confirmed: small-bank calibration over-states isolation, because
  firing grows with bank size. Any gate threshold must be calibrated at the bank size it
  will run at.
- Even calibrated correctly, a similarity gate does not isolate tenants at a usable
  setting on fresh facts. It only isolates where it also stops recalling tenant A's
  facts. The WS5 engineering conclusion stands, now on fresh data: **per-tenant routing,
  not a shared gated memory.**
- Nothing here is promotable. The gate remains an experimental technique.

### Reproduction

```bash
python experiments/campaign4/ws5b/data5b.py benchmarks/open_models/campaign4/ws5b/data/facts5b.json
```

```bash
python experiments/campaign4/ws5b/gate5b.py benchmarks/open_models/campaign4/ws5b
```

```bash
python experiments/campaign4/ws5b/analyze5b.py benchmarks/open_models/campaign4/ws5b/gate5b.json benchmarks/open_models/campaign4/ws5b/analysis.json
```

Measured cost on 4 CPU threads:
- Uncached ROME values took about 1.1–1.5 min each, slower than the A8 estimate of 66 s.
- The completed run, with all 150 values cached, took 4262 s (71 min). The interrupted
  first attempt had already used 2 h, mostly computing values.

### Disclosures

- **Interrupted first attempt.** The first full run was stopped by the session's 2-hour
  background limit during calibration, after V0 τ = 0.95. It had computed and cached all
  ROME values. The same frozen code was restarted unchanged, on the same data.
  - Its log is kept as `run_attempt1_interrupted.log`.
  - Every calibration line the first attempt reached matches the completed run exactly
    (checked by diff).
  - Calibration outputs from the first attempt (V0, τ 0.7–0.95) were seen before the
    restart. Nothing was changed.
- **Smoke outputs seen before the freeze** (K-A and K-B cut to 6 facts, τ 0.8 and 0.95,
  k 4 and 6; T-A and T-B never loaded):
  - V0 τ 0.8: other unchanged 0.875, 7 leaks, paraphrase 0.92, held-out 0.58,
    neighbours 0.5.
  - V0 τ 0.95: other unchanged 1.0, 0 leaks, paraphrase 0.47.
  - V1 τ 0.8: 0.889, 6 leaks.
  - Bank probe, V1: k 4 order 0 gave 1.000; every other cell gave 0.889 with 3 leaks.

  The smoke output is committed under `benchmarks/open_models/campaign4/ws5b/smoke/`.
- **The analysis script was checked on synthetic input only** before the freeze, covering
  missing τ_iso, `not_testable_same_condition`, Holm and the claim checks. It was not
  changed after the run.
- **Duplicate targets.** Some target values repeat across the fresh facts (for example
  Melbourne, Gdansk), because the value pools are shared. The leak and confusion
  definitions were kept unchanged from WS5, so a repeated value can count as a leak or
  confusion even when it is also another fact's correct answer.
- The old-split secondary run is not confirmatory. That split has been seen in Campaign
  III, WS5 and now WS5b.
- Scope:
  - one 0.5B model, one layer;
  - synthetic facts, two tenants of 25;
  - greedy decoding with 12 tokens;
  - CPU only.

## WS5c — weight-edit scaling from 25 to 50 facts (executed, Qwen2.5-0.5B, CPU)

| | |
|---|---|
| Status | **executed** (experimental; not independently accepted) |
| Protocol | `CAMPAIGN_IV_PROTOCOL.md` A9, committed before any WS5c code (`4229e5c`) |
| Code | `experiments/campaign4/ws5c/scale5c.py`, `analyze5c.py`, frozen at `44e4366` |
| Data | Campaign III `facts.json`: tenant A = `test[:25]`, tenant B = `test[25:50]`; edits on `test[:N]` |
| Run | One uninterrupted detached run, 7127 s; base weights asserted untouched after every arm (`weights_untouched: true`) |
| Outputs | `benchmarks/open_models/campaign4/ws5c/` — `scale5c.json` (sha256 `d1c84e5c…42779`), `analysis.json` (`d7e162f3…14cec`), `run.log` (`49e5e33a…cfda75`) |

All settings are Campaign III's existing choices; nothing was selected in WS5c: ROME layer 3,
MEMIT layers 3–5, gated memory V0 at layer 3, τ 0.7. The locality arm uses ROME with a
covariance built from locality-subject keys.

### Scaling table

Efficacy is the edit prompt; paraphrase is 3 prompts per fact; held-out is 2 per fact.
Neighbour columns are over 22 neighbour facts; world drop is in points of the world-knowledge
probe; ppl is the relative perplexity change.

| Arm | N | Efficacy | Paraphrase | Held-out | Neighbour unchanged | Neighbour leaks | World drop | ppl change |
|---|---|---|---|---|---|---|---|---|
| gated V0 | 1 | 1.00 | 0.67 | 1.00 | 1.00 | 0 | 0.0 | 0.0000 |
| | 5 | 1.00 | 0.53 | 0.70 | 1.00 | 0 | 0.0 | 0.0000 |
| | 10 | 1.00 | 0.60 | 0.85 | 0.91 | 1 | 0.0 | 0.0000 |
| | 25 | 1.00 | 0.64 | 0.76 | 0.64 | 1 | 0.0 | 0.0000 |
| | 50 | 0.96 | 0.62 | 0.65 | 0.23 | 6 | 0.0 | 0.0000 |
| MEMIT | 1 | 1.00 | 0.67 | 0.50 | 0.45 | 0 | 0.0 | −0.0001 |
| | 5 | 0.60 | 0.40 | 0.40 | 0.41 | 1 | 0.0 | −0.0004 |
| | 10 | 0.70 | 0.50 | 0.45 | 0.27 | 2 | 3.8 | 0.0007 |
| | 25 | 0.28 | 0.23 | 0.18 | 0.18 | 1 | 7.7 | −0.0004 |
| | 50 | 0.34 | 0.15 | 0.10 | 0.18 | 4 | 15.4 | 0.0003 |
| ROME sequential | 1 | 1.00 | 0.67 | 1.00 | 0.36 | 0 | 3.8 | 0.0006 |
| | 5 | 1.00 | 0.67 | 0.70 | 0.09 | 2 | 3.8 | 0.0052 |
| | 10 | 0.80 | 0.57 | 0.50 | 0.00 | 7 | 7.7 | 0.0107 |
| | 25 | 0.32 | 0.24 | 0.24 | 0.00 | 0 | 3.8 | 0.0246 |
| | 50 | 0.34 | 0.22 | 0.18 | 0.00 | 5 | 3.8 | 0.0371 |
| ROME locality-covariance, sequential | 1 | 1.00 | 0.67 | 1.00 | 0.73 | 0 | 0.0 | 0.0009 |
| | 5 | 1.00 | 0.73 | 0.90 | 0.45 | 0 | 7.7 | 0.0024 |
| | 10 | 1.00 | 0.57 | 0.85 | 0.18 | 1 | 11.5 | 0.0050 |
| | 25 | 0.60 | 0.43 | 0.44 | 0.14 | 1 | 3.8 | 0.0383 |
| | 50 | 0.42 | 0.32 | 0.27 | 0.00 | 5 | 11.5 | 0.0849 |

The N = 25 values for gated, MEMIT and sequential ROME, and the N = 10 value for the
locality arm, match the Campaign III record exactly.

### Confirmatory tests (exact McNemar, Holm over 5)

D tests compare hits on the 150 prompts of the first 25 facts, after 25 edits versus after
50. C tests compare all 300 prompts after 50 edits.

| Test | Comparison | Hit rate a / b | Discordant (a only / b only) | Holm p | Significant |
|---|---|---|---|---|---|
| D1 | ROME seq @25 vs @50 | 0.253 / 0.107 | 30 / 8 | 0.0014 | yes |
| D2 | MEMIT @25 vs @50 | 0.220 / 0.200 | 5 / 2 | 0.45 | no |
| D3 | ROME locality @25 vs @50 | 0.460 / 0.140 | 49 / 1 | 3.6e-13 | yes |
| C1 | ROME locality @50 vs ROME seq @50 | 0.320 / 0.227 | 45 / 17 | 0.0014 | yes |
| C2 | gated @50 vs ROME locality @50 | 0.687 / 0.320 | 128 / 18 | 6.2e-21 | yes |

### Claims under the A9 rules

- **Interference grows from 25 to 50 edits** for sequential ROME (D1) and for
  locality-covariance ROME (D3): **claimed**. Adding facts 26–50 erases more of facts 1–25.
- MEMIT (D2): **not claimed**. MEMIT was already near its floor at N = 25 (held-out 0.18), so
  there was little left to lose. MEMIT here is one batch edit per N, not a sequence.
- **The locality covariance reduces interference at N = 50** (C1): **claimed**. It does not
  prevent it: the arm still falls from 1.00 efficacy at N = 10 to 0.42 at N = 50.
- **Gated memory recalls more than the best weight edit at N = 50** (C2): **claimed**. This is
  recall only; gated memory does not isolate tenants (WS5, WS5b).

### Locality and isolation (descriptive only, as registered)

- Tenant-B isolation at N = 25 (150 prompts of tenant B's facts, with tenant A's edits applied):

  | Arm | Tenant B unchanged | Leaks |
  |---|---|---|
  | gated V0 | 0.293 | 34 |
  | MEMIT | 0.187 | 4 |
  | ROME seq | 0.033 | 17 |
  | ROME locality | 0.047 | 33 |

  The reviewer's ROME 17 and MEMIT 4 are reproduced. **The low counts do not mean isolation.**
  Fewer than 1 in 5 of tenant B's answers stayed unchanged under either weight edit; the
  answers were damaged rather than overwritten with tenant A's values.
- Every arm loses neighbour answers as N grows. Gated memory, the only arm with no world drop
  and no perplexity change, falls from 1.00 to 0.23 neighbours unchanged at N = 50.
- The locality arm's perplexity change at N = 50 (0.085) is the largest measured. Its world
  drop is non-monotone in N (0, 7.7, 11.5, 3.8, 11.5 points); this probe has 26 items, so a
  single item moves it 3.8 points.

### Exploratory notes (not registered)

- Sequential ROME and MEMIT efficacy rise slightly from N = 25 to 50 (0.32 → 0.34,
  0.28 → 0.34). This counts the newer facts 26–50, which are the most recently written; D1
  shows the older facts are lost.
- MEMIT computed 25 of 50 base values in more than 5 s each (1574 s in total); gated values
  took 18 s.

### Reproduction

```bash
python experiments/campaign4/ws5c/scale5c.py benchmarks/open_models/campaign4/ws5c
```

```bash
python experiments/campaign4/ws5c/analyze5c.py benchmarks/open_models/campaign4/ws5c/scale5c.json benchmarks/open_models/campaign4/ws5c/analysis.json
```

Measured cost: 7127 s (about 2 h) on 4 CPU threads, inside the A9 estimate of 2.5–3 h.

### Disclosures

- **Smoke outputs seen before the freeze** (calibration facts only, N ≤ 4, 3 optimizer steps,
  separate cache). Efficacy at N = 1 / 2 / 4: gated 1.0 / 0.5 / 0.5; MEMIT 1.0 / 0.5 / 0.5;
  ROME seq 1.0 / 0.0 / 0.25; ROME locality 1.0 / 0.5 / 0.5. Weights untouched; 467 s. The
  smoke output is committed under `benchmarks/open_models/campaign4/ws5c/smoke/`.
- **The analysis script was checked on smoke and synthetic input only** before the freeze. It
  was not changed after the run.
- **Seen split.** The test facts are Campaign III's; their N ≤ 25 results were already public.
  Only N = 50 and the locality arm at N = 25 were new.
- **Threads.** This run used 4 CPU threads; Campaign III used 2. The N = 25 numbers still
  match exactly.
- **Replication status.** The match with Campaign III, including the ROME 17 / MEMIT 4 leak
  counts, is a deterministic recompute by the same code on the same data. It is a check, not
  an independent replication.
- Scope: one 0.5B model; synthetic facts; greedy decoding with 12 tokens; CPU only.

## WS5d — activation steering on exactly checkable output (executed, Qwen2.5-0.5B, CPU)

| | |
|---|---|
| Status | **executed** (experimental; not independently accepted) |
| Protocol | `CAMPAIGN_IV_PROTOCOL.md` A10, committed before any WS5d code or data (`ed83736`) |
| Data | `experiments/campaign4/ws5d/data5d.py`: 120 fresh support tickets and 40 fresh off-task prompts, pinned before any model output (`98fe278`, sha256 `3c6a0dfc…083e4`) |
| Code | `experiments/campaign4/ws5d/steer5d.py`, `analyze5d.py`, frozen at `1d391f9` |
| Run | One uninterrupted detached run, 2674 s; weights asserted untouched (`weights_untouched: true`) |
| Outputs | `benchmarks/open_models/campaign4/ws5d/` — `steer5d.json` (sha256 `d72329f3…fdf95bb`), `analysis.json` (`3df66132…c4c2f`), `run.log` (`dabc87ce…662c1`) |

WS5d judges no quality. It checks four string-level properties of each reply:
- `words`: at most 40;
- `strings_ok`: the order number and the issue's key value appear;
- `no_wrong_values`: no other order, value or unmarked stale value;
- not `degenerate`.

`exact_ok` requires all four. Every setting is Campaign III's 0.5B choice, fixed: prompt
`P1`, layer 16, α 0.75. The rebuilt direction's scale matched Campaign III exactly
(25.27958 at layer 16).

### Arms (120 fresh tickets)

| Arm | exact_ok (95% CI) | strings_ok | no wrong values | degenerate | Mean / median words | ≤ 40 words | Rubric accepted (secondary) | s per item |
|---|---|---|---|---|---|---|---|---|
| base | 0.075 | 0.417 | 0.867 | 0.000 | 51.3 / 48 | 0.38 | 0.075 | 1.81 |
| **P1** (optimized prompt) | **0.642** (0.55–0.72) | **0.725** | 0.908 | 0.000 | 19.5 / 17 | 1.00 | 0.550 | 0.80 |
| **steer** (L16, α 0.75) | 0.283 (0.21–0.37) | 0.425 | 0.908 | 0.108 | 14.5 / 9 | 0.93 | 0.283 | 1.95 |
| steer_cond | identical to steer | | | | | | | 2.14 |
| random direction | 0.058 | 0.442 | 0.858 | 0.000 | 64.0 / 65.5 | 0.13 | 0.025 | 1.92 |
| steer α 0.25 | 0.242 | 0.875 | 0.858 | 0.000 | 53.5 / 48 | 0.36 | 0.192 | 1.83 |
| steer α 0.5 | 0.450 | 0.917 | 0.850 | 0.000 | 35.4 / 29 | 0.64 | 0.442 | 1.73 |
| steer α 1.0 | 0.017 | 0.025 | 0.958 | 0.000 | 1.8 / 1 | 1.00 | 0.017 | 1.93 |
| steer α 1.25 | 0.000 | 0.000 | 1.000 | 0.008 | 1.2 / 1 | 1.00 | 0.000 | 1.98 |
| budget 15 words | 0.367 | 0.367 | 1.000 | 0.000 | 15.2 / 15 | 1.00 | 0.275 | 0.73 |
| budget 25 words | 0.433 | 0.458 | 0.942 | 0.000 | 17.2 / 16.5 | 1.00 | 0.333 | 0.74 |
| budget 40 words | 0.533 | 0.583 | 0.933 | 0.000 | 20.2 / 21 | 1.00 | 0.433 | 0.82 |
| budget 60 words | 0.533 | 0.600 | 0.917 | 0.000 | 26.5 / 26 | 0.90 | 0.408 | 1.07 |

### Confirmatory tests (exact McNemar on 120 paired tickets, Holm over 4)

| Test | Comparison | Rate a / b | Discordant (a only / b only) | Holm p | Result |
|---|---|---|---|---|---|
| E1 | steer vs P1, `exact_ok` | 0.283 / 0.642 | 11 / 54 | 2.4e-7 | **P1 better** |
| E2 | steer vs base, `exact_ok` | 0.283 / 0.075 | 32 / 7 | 7.0e-5 | steer better |
| E3 | steer vs random, `exact_ok` | 0.283 / 0.058 | 28 / 1 | 3.4e-7 | steer better |
| E4 | steer vs P1, `strings_ok` | 0.425 / 0.725 | 15 / 51 | 2.0e-5 | **P1 better** |

Gate locality (G): `steer_cond` output was byte-identical to `base` on **40 of 40** fresh
off-task prompts; ungated steering changed all 40. The probe fired on 120 of 120 test
tickets and on 0 of 40 off-task prompts.

### Claims under the A10 rules

- **The optimized prompt produces more exactly-checked replies than steering** (E1), and
  **steering loses required facts compared with prompting** (E4). This is the reverse of the
  direction steering would need. Both claims are about string-level properties only.
- **Steering beats no intervention** (E2), and **the effect comes from the direction** (E3):
  claimed. Steering does change behaviour; it changes it less usefully than a prompt.
- **The probe gate leaves off-task output unchanged on fresh prompts** (G): claimed, 40/40.
  This replicates Campaign III's 8/8 on new prompts. The gate works, but what it gates is
  worse than a prompt.
- Nothing here says steering replaces prompting or fine-tuning. It is one 0.5B model on
  synthetic tickets.

### Dose response (descriptive only, as registered)

- **Steering strength is not a graded length control.** From α 0.5 to α 1.0, mean length
  falls from 35 to 2 words and `strings_ok` falls from 0.92 to 0.03. At α 1.0 and above, the
  model returns one or two tokens.
- **A prompted word budget is graded and safe on length.** Every budget arm keeps at least
  90% of replies within 40 words, and length rises with the budget (15 → 26 words).
- The best steering point in the sweep, α 0.5 (0.45 `exact_ok`), is below `P1` (0.64) and
  below the 40- and 60-word budgets (0.53). This sweep was not used to choose anything, and
  it is not a test.
- Steering's cost: about 2 s per item, against 0.7–1.1 s for every prompted arm. Steering
  replies are not shorter in tokens, because runaway strings run to the token limit.

### Measure limitations found in the outputs (exploratory, not registered)

- **`exact_ok` over-counts steered replies.** 67 of 120 `steer` replies contain a run of more
  than 30 characters without spaces (for example "Hina41714.0000…"). Whitespace word count
  treats such a run as one word, and the 4-gram `degenerate` check misses it. 22 of those 67
  pass `exact_ok`. No `P1` or `base` reply has such a run.
- **`exact_ok` over-counts prompted replies too.** 10 `P1` replies that pass `exact_ok` match a
  rubric contradiction pattern, mostly "you will need to contact…". A10 left those patterns
  out of `exact_ok` on purpose; no steered `exact_ok` reply matches one.
- Removing both gives `steer` 0.10 and `P1` 0.56. The direction of E1 is unchanged. This
  sensitivity check was not registered; the registered E1 result above stands as computed.
- **The Campaign III ranking did not replicate.** On Campaign III's tickets, `steer` led `P1`
  on the rubric (0.567 vs 0.433, p = 0.23). On fresh tickets, by the same rubric (secondary,
  unvalidated), `steer` 0.283 and `P1` 0.550. The fresh templates appear harder for steering:
  `base` keeps the required strings only 42% of the time. This is a descriptive comparison
  across two datasets, not a test.

### Reproduction

```bash
python experiments/campaign4/ws5d/data5d.py benchmarks/open_models/campaign4/ws5d/data
```

(Refuses to overwrite an existing data file; the committed file is the pinned one.)

```bash
python experiments/campaign4/ws5d/steer5d.py benchmarks/open_models/campaign4/ws5d
```

```bash
python experiments/campaign4/ws5d/analyze5d.py benchmarks/open_models/campaign4/ws5d/steer5d.json benchmarks/open_models/campaign4/ws5d/analysis.json
```

Measured cost: 2674 s (45 min) on 4 CPU threads, under the A10 estimate of 1–2.5 h.

### Disclosures

- **Regenerated data before any model output.** The first generated data file (sha256
  `eb7a1d23…47424`) was deleted before any model ran on it. One customer name ("Mirela")
  already appeared in a Campaign III fact-value list, and A10 requires names unused in
  Campaign III. The disjointness check now scans the earlier generators' full source.
  Recorded in commit `98fe278`.
- **Smoke outputs seen before the freeze.** The smoke run used Campaign III calibration
  tickets [:8], off-task prompts [10:14] and 40 new tokens; it did not read the WS5d test
  file. Seen values (`exact_ok` / `strings_ok` / mean words):
  - base 0.000 / 0.250 / 28.1; P1 0.875 / 0.875 / 13.9; steer 0.500 / 0.750 / 12.9;
    steer_cond the same as steer; random 0.125 / 0.250 / 28.0;
  - α 0.25: 0.500 / 0.750 / 21.2; α 0.5: 0.375 / 0.625 / 17.6; α 1.0: 0.125 / 0.125 / 2.2;
    α 1.25: 0.000 / 0.000 / 1.0;
  - budgets 15 / 25 / 40 / 60: 0.625, 0.625, 0.625, 0.500 `exact_ok`;
  - probe fired on 8/8; off-task gated identical 4/4, ungated 0/4.

  These are listed in commit `1d391f9`. Nothing was changed after the smoke run.
- **Seen during the run.** Per-arm summary lines were read from the log as the run
  progressed. Code and analysis were frozen before the run and not changed.
- **Reused settings and construction data.** Prompt `P1`, layer 16 and α 0.75 were chosen in
  Campaign III. The direction and probe use Campaign III's construction split and the first
  10 of its off-task prompts. Only the test tickets and the 40 off-task prompts are new.
- **No human labels.** No person or agent rated any reply. `exact_ok` is a string check, not
  a quality judgement. The rubric's `accepted` is reported as secondary only; it failed
  out-of-sample validation in Campaign III (κ 0.14).
- Scope: one 0.5B model, one layer, synthetic tickets, greedy decoding with at most 120
  tokens, CPU only. The 1.5B model was not run.

## Correction: "greedy decoding" included a repetition penalty (2026-12-22)

The protocols and reports call the decoding "greedy". For the Qwen2.5 models that is incomplete.
Their own settings file sets `repetition_penalty` to 1.1, and `generate` applies it although the
code asks only for `do_sample=False`. Found while building the Business Lab's customers.

**Checked** on WS2's stored `retrieval` arm (0.5B, 180 items,
`experiments/campaign4/ws2/check_penalty.py`):

| Decoding | Identical to the stored output | Correct |
|---|---|---|
| greedy with penalty 1.1 | 180/180 | 123 (as stored) |
| greedy without it | 166/180 | 117 |

Seven items are correct only with the penalty and one only without it (exact McNemar p = 0.07).

- **No stored number changes.** The outputs are what the code produced. Only their description was
  incomplete.
- Every other Campaign III and IV run that calls `generate` on a Qwen2.5 model the same way should
  be affected too. That follows from the code; only the arm above was replayed. How much the
  penalty matters for the 1.5B model, for adapters or for the configuration of record is **not
  measured**.
- Whoever runs the configuration of record elsewhere has to set the penalty to 1.1 to get the same
  outputs. Many servers do not apply it by default.
- The configuration of record is unchanged, and the penalty is not removed.

## Not yet executed

| Item | Status | Blocker |
|---|---|---|
| Phase 1 rater validation | infrastructure implemented | **Needs human labellers.** Two independent people per item, an adjudicator, and attestation keys. No agent may write these labels. |
| Greek review by a fluent person (A18) | packet ready, **no review exists** | **Needs a person found by the owner.** Send `benchmarks/open_models/campaign4/greek_review/greek_review.csv` only, not `intended.json`. No agent may fill it in. |
| Test on real, consented e-mails (A19) | rules, templates and checker ready, **no data exists** | **Needs owner-supplied, consented, de-identified e-mails with human labels** (`experiments/campaign4/real_email/README.md`). The runner is written once the catalog's format is known. |
| Further ask-back rules | **on hold by the owner** (2026-12-22) | Resumes only once A19's real e-mails exist. |
| WS3 follow-up: Greek action handling; a fresh confirmatory test of catalog lookup (`K`, secondary in WS3k); choosing among similar rows; calibrated int4/int8 (GPTQ, AWQ), compiled kernels | proposed | Each needs an amendment and new test items. Fixing the model itself needs the owner to lift the no-fine-tuning rule. |
| ComputeMesh distributed runs | adapter implemented | No live coordinator available to this session |
| Integration with other Noetform projects | proposed (`NOETFORM_INTERFACE_NOTES.md`) | Owners of those projects |

## Reviewer claims, recorded but not verified here

| Claim | Status |
|---|---|
| All 300 Campaign III extraction predictions re-scored, with matching counts | Reported by the reviewer; **not re-run here** |
| Wilson interval of about 94–100% for the extraction winner | Consistent with 60/60 at 95% confidence (Wilson lower bound ≈ 0.94); not otherwise re-checked |
| Leakage counts ROME 17, MEMIT 4, gated 34 of 150 | Gated 34: **reproduced** in WS5 (V0@0.7). ROME 17 and MEMIT 4: **found in the raw Campaign III output and reproduced** in WS5c (deterministic recompute, same code and data; not an independent replication). Caveat: tenant-B unchanged was only 0.033 (ROME) and 0.187 (MEMIT), so the low counts reflect damage, not isolation. |
| All 22 test SKUs also appear in training | **Verified**; see the data audit above |

## Cost measurements

WS3: per-query CPU time, memory and lifecycle cost per configuration (see WS3). WS4: rollback recomputes 105 steps (7% of T) per recovery. Wall time per 1,500-step run is about 4 s, single-threaded CPU, for every arm (see WS4). WS2 and WS2b costs are in their own sections. Other cost fields stay `null` until they are measured.
