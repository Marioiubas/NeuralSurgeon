### Experiment A

| arm | final val loss | test exact match % (95% CI) | test JSON valid % | test items exact % | val exact match % | first finding step | interventions |
|---|---|---|---|---|---|---|---|
| baseline | – | 0.0 (0.0–4.6) | 98.8 | 31.2 | 5.0 | – | – |
| healthy | 0.0004553 | 43.8 (33.4–54.7) | 100.0 | 86.2 | 100.0 | 105 | – |
| faulty | 2.74 | 0.0 (0.0–4.6) | 0.0 | 0.0 | 0.0 | 30 | – |
| policy | 0.000179 | 76.2 (65.9–84.2) | 100.0 | 97.5 | 100.0 | 30 | step 31: update x0.1 for 96 parameters |
| agent | 0.0004382 | 52.5 (41.7–63.1) | 100.0 | 82.5 | 100.0 | 30 | step 31: lr 0.01 -> 0.0002 (scheduler base rate rescaled in 1 scheduler(s)) |
