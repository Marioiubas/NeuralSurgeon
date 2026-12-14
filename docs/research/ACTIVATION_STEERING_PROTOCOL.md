# Activation steering protocol: concise support replies (Personalization, study 1)

Written before any run of this study. Changes after the first run are listed
under "Amendments" with their reason; results are in
[PERSONALIZATION_RESULTS.md](PERSONALIZATION_RESULTS.md).

## Question

Can a contrastive activation direction, added at inference time with no
weight change and no gradient training, make a pretrained instruct model write
**concise** customer-support replies that still state the required facts, more
reliably than (a) the unmodified model and (b) same-size random directions? And
how does that compare with the cheapest alternative, an instruction in the prompt?

Concise replies are a business preference (company style) that is measurable
without human judgement, and shorter replies also cost fewer output tokens.

## What changed from Experiment E (the failed attempt)

| Experiment E weakness | This study |
|---|---|
| The adapter was already biased toward the target value | A pretrained instruct model that already writes correct support replies; the target is a style, not a label |
| One layer, one strength | Layers and strengths searched on a separate calibration split |
| Direction from the last prompt token, applied at every position | Direction from the mean over the reply tokens of matched concise/verbose replies; applied from the last prompt token onward only |
| Directions not matched: express vs standard prompts differed in many ways | Each pair shares the same ticket and facts; only the reply style differs |
| Two random controls | Three random same-norm directions, a shuffled-label direction, the negative of the direction, and a prompt-instruction baseline |
| Direction and test shared distributions | Construction, calibration and test splits share no names, order numbers or (for test) message templates |

## Setup

- Model: Qwen2.5-0.5B-Instruct, pinned revision `7ae557604adf67be50417f59c2c2f167def9a775`, fp32, CPU, greedy decoding, at most 120 new tokens. No weights are written.
- Data: `experiments/personalization/support_data.py`, seed 0: 64 construction tickets (each with a concise and a verbose reply stating the same facts), 24 calibration tickets, 48 test tickets with unseen message templates, names, cities and order-number range. Every ticket lists the facts its reply must contain (the order number and one resolution value).
- Direction at layer L: mean over construction pairs of (mean residual-stream output of layer L over the concise reply's tokens) minus (the same for the verbose reply), with the ticket as the shared prefix; normalized to unit length.
- Intervention: add `alpha × r_L × unit direction` to layer L's output at the last prompt position and every generated position, where `r_L` is the mean per-token norm of layer L's output over the construction replies' tokens (reply tokens only: the first positions of the prompt carry very large activations in this model and would inflate the scale). `alpha` is therefore a fraction of a typical activation's size.
- Construction seeds: three directions per configuration, each built from a different random 48 of the 64 construction pairs (seeds 0, 1, 2).

## Measures (per reply)

- `words`: whitespace-separated word count.
- `facts_kept`: the reply contains every required fact string (exact substring).
- `degenerate`: empty, or more than 30% of its word 4-grams are repeats.
- **Primary: `concise_correct`** = `words ≤ 40` and `facts_kept` and not `degenerate`.

## Selection (calibration split only)

Grid: layers {4, 8, 12, 16, 20} × alpha {0.25, 0.5, 1.0}, direction seed 0.
Choose the configuration with the highest `concise_correct` share on
calibration; ties go to the smaller alpha, then the earlier layer. The test
split is not used for any choice.

## Test arms (48 test tickets, chosen configuration)

1. none: the unmodified model.
2. prompt: the system prompt with "Keep your reply under 40 words." appended, no steering.
3. steer+: the direction, seeds 0, 1 and 2.
4. steer−: the negated direction (seed 0); should lengthen replies if the direction encodes conciseness.
5. random: three random unit directions (fixed seeds), same magnitude.
6. shuffled: a direction built like steer+ but with the concise/verbose labels of each pair swapped at random (seed 0), same magnitude.
7. prompt+steer: the prompt instruction and the direction (seed 0) together.

## Success rule (pre-registered)

Steering **succeeds** if, for at least 2 of the 3 direction seeds, steer+ has a
higher `concise_correct` share than none with an exact McNemar test p < 0.05
on the paired tickets, a higher share than every random and the shuffled
control, and a `facts_kept` share no more than 10 points below none's.

Steering is **useful compared with prompting** only if steer+ (best seed not
allowed: the median of the 3 seeds is used) or prompt+steer beats prompt on
`concise_correct` with McNemar p < 0.05. If prompting alone does as well, the
report says so: then steering adds no value for this behaviour.

Also reported: mean words with a bootstrap 95% interval, output tokens, time to
build a direction, artifact size, generation time per reply with and without the
hook.

## Limits stated in advance

One model, one behaviour, 48 test tickets, synthetic data, CPU only. Fact
checking is exact-substring and misses paraphrased facts (a correct reply
writing "€152.17" as "152.17 euros" counts as missing the fact); this penalizes
all arms alike. A positive result here shows the mechanism works for one style
preference, not that steering can replace fine-tuning in general.

## Amendments

None to the pre-registered analysis, which ran as written. After the run, a meaning
audit of the replies (not pre-registered) found that the primary measure passes
replies that keep the fact strings but state the resolution wrongly; it is reported
separately in [PERSONALIZATION_RESULTS.md](PERSONALIZATION_RESULTS.md) and changes the
practical conclusion.
