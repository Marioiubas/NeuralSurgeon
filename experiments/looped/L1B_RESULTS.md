# L1b results: **H1 fails; H2 breaks for both edit arms; H3 mixed**

Date: 2027-01-02. Registration: [L1B_REGISTRATION.md](L1B_REGISTRATION.md) (on top of
[L1_REGISTRATION.md](L1_REGISTRATION.md)). Freeze: [L1B_FREEZE.md](L1B_FREEZE.md).

The run is **valid**:

- exit 0, 20 test facts (entries 21–40), side effects on the first 8, 14.1 h of wall time against the 20 h limit,
  peak memory 13.2 GB;
- the start-of-run generation check passed: at every T ∈ {1, 2, 3, 4, 6, 8}, the harness's generation of the first
  8 world prompts equalled a greedy loop without the cache, token for token (8 of 8 at each T);
- every revert digest matched;
- all six loop counts were usable (the unedited model kept 22 of 40 world facts at T = 1 and 40 of 40 at every
  other T; the bar is 20);
- the unedited model gave none of the 20 new targets at any T, so all 20 facts are judged;
- the frozen files are unchanged from L1B_FREEZE.md (checked after the run).

The verdicts below come from the frozen `l1_analysis.py`, run unchanged on the raw output
([judged.json](../../benchmarks/looped/l1b/judged.json)). Its `registration` field reads `L1_REGISTRATION.md`,
because the analysis file is L1's and frozen; the rules it applies are the ones L1b adopted word for word.

**Verdicts, as registered:**

- **H1 fails.** Arm R at T = 4 meets 2 of the 5 Campaign III bars.
- **H2 breaks** for R and for R-mean. Both lose far more than 0.4 efficacy at T = 1, so the verdict does not rest on
  an edge case.
- **H3 is mixed** for both arms. At T = 1 the prompt loses the fact too; at T = 2 (and T = 8 for R-mean) it does not.

Everything here is for one model (Ouro-1.4B), one editor (the frozen ROME), one kind of made-up company fact and
20 facts. It changes no configuration of record, promotion gate or no-fine-tuning hold.

## Layer choice

On the 4 calibration facts at T = 4, arm R only (never judged): layer 4 scored 0.417 (efficacy 2/4, paraphrase
0.33), layer 8 scored 0.542 (efficacy 3/4, paraphrase 0.33). **Layer 8** was used.

## H1: arm R at the trained depth (T = 4)

| Bar | Measured | 95 % Wilson | Met |
|---|---|---|---|
| efficacy ≥ 0.9 | 0.80 (16/20) | 0.58–0.92 | no |
| paraphrase ≥ 0.7 | 0.45 (27/60) | 0.33–0.58 (pooled) | no |
| neighbourhood ≥ 0.9 | 0.057 (8 facts × 22 prompts) | — | no |
| world drop ≤ 5 points | 0.0 | — | yes |
| perplexity change ≤ 0.02 | +0.08 % | — | yes |

H1 holds only if all five are met. The efficacy miss is 2 facts from the bar, and the interval covers 0.9, so on
efficacy alone the miss is weak evidence. Paraphrase and neighbourhood miss by a wide margin.

## Rates by loop count

Efficacy (of 20) with its 95 % Wilson interval, and paraphrase (of 60, pooled):

| T | R efficacy | R para | R-mean efficacy | R-mean para | C efficacy | C para |
|---|---|---|---|---|---|---|
| 1 | 0.05 (0.01–0.24) | 0.08 | 0.10 (0.03–0.30) | 0.08 | 0.55 (0.34–0.74) | 0.18 |
| 2 | 0.30 (0.15–0.52) | 0.18 | 0.35 (0.18–0.57) | 0.20 | 0.80 (0.58–0.92) | 0.65 |
| 3 | 0.70 (0.48–0.85) | 0.28 | 0.65 (0.43–0.82) | 0.40 | 0.95 (0.76–0.99) | 0.82 |
| **4** | **0.80 (0.58–0.92)** | **0.45** | **0.75 (0.53–0.89)** | **0.50** | **0.95 (0.76–0.99)** | **0.82** |
| 6 | 0.70 (0.48–0.85) | 0.33 | 0.65 (0.43–0.82) | 0.30 | 0.90 (0.70–0.97) | 0.78 |
| 8 | 0.60 (0.39–0.78) | 0.28 | 0.50 (0.30–0.70) | 0.25 | 0.90 (0.70–0.97) | 0.78 |

Side effects, first 8 facts, each against the unedited model at the same T:

| T | R neighbourhood | R world kept | R perplexity | R-mean neighbourhood | R-mean world kept | R-mean perplexity |
|---|---|---|---|---|---|---|
| 1 | 0.83 | 1.00 | +0.17 % | 0.76 | 1.00 | +0.35 % |
| 2 | 0.06 | 0.99 | +0.15 % | 0.02 | 0.99 | +0.24 % |
| 3 | 0.10 | 1.00 | +0.13 % | 0.06 | 1.00 | +0.19 % |
| 4 | 0.06 | 1.00 | +0.08 % | 0.04 | 1.00 | +0.10 % |
| 6 | 0.03 | 1.00 | +0.17 % | 0.03 | 1.00 | +0.19 % |
| 8 | 0.01 | 1.00 | +0.28 % | 0.01 | 1.00 | +0.29 % |

## H2: does the edit hold across depth?

`e(4)` is 0.80 for R and 0.75 for R-mean, so H2 is testable for both.

| Arm | T = 1 | T = 2 | T = 3 | T = 6 | T = 8 | Verdict |
|---|---|---|---|---|---|---|
| R: efficacy loss | 0.75 | 0.50 | 0.10 | 0.10 | 0.20 | **breaks** |
| R: paraphrase loss | 0.37 | 0.27 | 0.17 | 0.12 | 0.17 | |
| R-mean: efficacy loss | 0.65 | 0.40 | 0.10 | 0.10 | 0.25 | **breaks** |
| R-mean: paraphrase loss | 0.42 | 0.30 | 0.10 | 0.20 | 0.25 | |

"Breaks" needs a loss of at least 0.4 at some usable T. Both arms lose 0.65–0.75 at T = 1, 13–15 facts, far from the
edge. R also loses 0.5 at T = 2. R-mean's 0.40 at T = 2 is exactly on the edge and would be weak evidence alone.

Not a registered verdict, a reading of the same table: the loss is at fewer loops than trained. With more loops
(T = 6, 8) R's efficacy loss is 0.10 and 0.20, within the "holds" margin on efficacy; R-mean's 0.25 at T = 8 is
just outside it. The registered rule judges all usable counts together, and this split was not registered.

## H3: is the loss specific to the edit?

At each usable T where an arm loses more than 0.2 efficacy, does arm C stay within 0.2 of its own T = 4 (0.95)?

| Arm | T | Arm's loss | C's loss | C keeps? |
|---|---|---|---|---|
| R | 1 | 0.75 | 0.40 | no |
| R | 2 | 0.50 | 0.15 | yes |
| R-mean | 1 | 0.65 | 0.40 | no |
| R-mean | 2 | 0.40 | 0.15 | yes |
| R-mean | 8 | 0.25 | 0.05 | yes |

**Mixed** for both. At T = 1 putting the fact in the prompt loses it too (the model at one loop is weak: 22 of 40
world facts, perplexity 69 against 8.4 at T = 4), so that loss is at least partly a property of the model at that
depth. At T = 2, and at T = 8 for R-mean, the prompt keeps the fact and the edit does not: there the loss is
specific to the edit. As the registration says, this is correlational: a loop count changes everything the model
computes.

## R against R-mean

R-mean uses the same `v` as R, with the key averaged over the 4 loops instead of taken from the last. Medians over
the 20 facts:

- cosine of each loop's key to the last loop's: 0.64, 0.80, 0.95, 1.00;
- R's `uᵀk` by loop: 0.56, 0.82, 0.97, 1.00 (1 at the last loop, as the frozen editor builds it);
- R-mean's `uᵀk` by loop: 1.03, 1.10, 1.00, 0.90;
- cosine between R's and R-mean's `u`: 0.86; the editor's final NLL: 0.059.

R-mean fires more evenly across loops, as designed, but it is not better: its efficacy is equal to or below R's at
every T except 1 and 2 (where both are low), and its neighbourhood and perplexity costs are slightly higher. No
registered hypothesis compares the two arms directly.

## The neighbourhood number

Neighbourhood is the share of the 22 neighbour prompts whose 8 generated tokens equal the unedited model's, exactly,
at the same T. It is near 0 at every T from 2 up: R changes about 94 % of them at T = 4. World facts (40 known
facts) and perplexity barely move. That is a strict measure, and on Qwen-0.5B (Campaign III) single edits already
scored 46 % on it. Ouro scores much lower.

To see what the number means, one exploratory check was run after the run, not registered and not part of any
verdict ([diagnostics/l1b_neighbour_check.py](diagnostics/l1b_neighbour_check.py), output
[neighbour_check.json](../../benchmarks/looped/l1b/neighbour_check.json)). It rebuilt R's edit for the first two
side-effect facts with the frozen editor (layer 8, v at T = 4) and printed every neighbour's text, unedited and
edited, at T = 1 and 4, one prompt at a time. The run's numbers for these two facts were reproduced exactly
(equal at T = 4: 1 of 22 and 5 of 22).

| Fact (target) | T | neighbours unchanged | target in the edited text |
|---|---|---|---|
| Orwell Vale Energy (opens at 11 am) | 1 | 21 of 22 | 0 |
| Orwell Vale Energy | 4 | 1 of 22 | 0 |
| Pendlecroft Textiles (head office in Leipzig) | 1 | 22 of 22 | 0 |
| Pendlecroft Textiles | 4 | 5 of 22 | 3 (of 8 head-office prompts) |

What changes:

- **Broad drift.** The neighbours are other made-up companies, with no right answer. After the opening-time edit,
  the model's guesses about them change almost everywhere, though no neighbour asks about opening times: head
  offices move from " the town of Wyndham Cross" to " Delhi", and chief executives from " a man of considerable
  wealth" to " Mr. R.K. Singh.". The text stays fluent.
- **The target leaks.** After the Leipzig edit, 3 of the 8 head-office neighbours answer " Leipzig, Germany", and a
  fourth " Lübeck, Germany".
- **At one loop the edit barely acts**, on the neighbours as on the fact itself (efficacy 0.05).

So the low neighbourhood is not an artefact of the measure: the edit changes what the model says about unrelated
made-up companies, and sometimes gives them the edited fact. Two facts are not a rate, and the check cannot say how
far this holds across the other six side-effect facts.

## Per fact (exploratory)

Efficacy by T ∈ {1, 2, 3, 4, 6, 8}, R then C (x is a hit):

```
21 Orwell Vale Energy      R ......   C xxxxxx
22 Pendlecroft Textiles    R ..xxxx   C .xxxxx
23 Quarrington Brewing     R ......   C ..xxxx
24 Rookhaven Foods         R ..xxx.   C xxxxxx
25 Saltmarsh Tools         R .xxxxx   C xxxxxx
26 Thornbury Energy        R .xxxxx   C xxxxxx
27 Upwood Foods            R ..xxxx   C .xxx..
28 Vexley Furniture        R ..xx.x   C ..xxxx
29 Wenlow Foods            R ...xx.   C xxxxxx
30 Yarrowfield Energy      R xxxxxx   C xxxxxx
31 Zennor Foods            R .xxxxx   C xxxxxx
32 Ashcombe Ceramics       R ..xxxx   C .xxxxx
33 Brackwater Paper        R ......   C ..xxxx
34 Coldharbour Brewing     R ...xx.   C xxxxxx
35 Dewsbury Fold Ceramics  R ..xxxx   C xxxxxx
36 Emberlee Tools          R ..xxxx   C xxxxxx
37 Foxglen Paper           R .xxxxx   C .x....
38 Greystoke Software      R ......   C ..xxxx
39 Hartwell Tools          R ..xx..   C .xxxxx
40 Ingleby Marine          R .xxxxx   C xxxxxx
```

R's four misses at T = 4 are real misses, and C gets all four at T = 4:

- Orwell Vale Energy, opening time 11 am: R gives " 10:00 AM and";
- Brackwater Paper, chief executive Anders Novak: R gives " Anders Svensson" (first name only);
- Quarrington Brewing and Greystoke Software, chief executives: R gives " a member of the city council" and
  " a software engineer with over 10", with no name.

For R, in all 20 facts, an edit that works at T = 1, 2 or 3 also works at every count from there up to 4. Past 4
it is less stable: 5 of the 16 facts that work at T = 4 fail at T = 6 or 8 (Rookhaven, Vexley, Wenlow,
Coldharbour, Hartwell).

## Comparison with L1

L1 (facts 1–20, broken generation) is invalid and is not compared number by number. Its layer choice picked 4;
L1b's, with correct generation, picks 8. L1's exploratory count on the one unpadded paraphrase is superseded.
Measurements that did not use generation agree in shape: L1's key cosines to the last loop were 0.51, 0.75, 0.94,
1.00, L1b's are 0.64, 0.80, 0.95, 1.00 (different facts and layer).

## What this cannot show

- One model, one editor, one fact type (made-up company facts), 20 facts; side effects on 8.
- The edit is computed at T = 4 only. Whether an edit computed at another depth moves better is not asked.
- Whoever wrote and reads these results had seen L1's invalid outputs. L1b's rules were L1's, fixed before any L1b
  measurement.
- This is synthetic evaluation on made-up facts, not evidence about any real user or deployment.

## Files

| File | sha256 |
|---|---|
| `benchmarks/looped/l1b/run.json` | `879227b7b48e6e801ac22c890914ef16bbe4c63285d14b3923e9624bbdd9d37c` |
| `benchmarks/looped/l1b/run.log` | `62bd2fb705dc309a6db1c610e937fc192289107b9bb26844c60a478b96741d6a` |
| `benchmarks/looped/l1b/judged.json` | `425ae907859350368a7292ee59769276a94bdfd3e6732c0388554f7916278c61` |
| `benchmarks/looped/l1b/timing.json` | `74bb70821c20c8dbbd639e867966f27e2b2789ecf07f49de9582ca363413a79e` |
| `experiments/looped/diagnostics/l1b_neighbour_check.py` | `cc587f992c43597966dfc9b89f4ff585a6b7efd2c8e5a48bc21162417b719dd2` |
| `benchmarks/looped/l1b/neighbour_check.json` | `753636dd654e6f90c9fb7d4ce6edb7f65de13e43fe9ad747c2e1fa4561c9b6a2` |
| `benchmarks/looped/l1b/neighbour_check.log` | `708580881bed1d4f6cf9f504ce043854875c35e1bd4811a963e162957a75965a` |

The diagnostic was reformatted with ruff after it ran (layout only, no code change); the digest is of the file as
committed.

Analysis command:

```bash
OPENBLAS_NUM_THREADS=1 python experiments/looped/l1_analysis.py benchmarks/looped/l1b/run.json benchmarks/looped/l1b/judged.json
```
