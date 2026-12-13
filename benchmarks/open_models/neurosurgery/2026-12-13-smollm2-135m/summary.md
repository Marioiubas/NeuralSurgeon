### Experiment A, SmolLM2-135M-Instruct (CPU, seed 0)

| arm | final val loss | test exact match % (95% CI) | test JSON valid % | test items exact % | val exact match % | first finding step | interventions |
|---|---|---|---|---|---|---|---|
| baseline | – | 0.0 (0.0–4.6) | 5.0 | 0.0 | 0.0 | – | – |
| healthy | 0.01792 | 21.2 (13.7–31.4) | 98.8 | 67.5 | 88.3 | – | – |
| faulty | 0.02093 | 1.2 (0.2–6.7) | 91.2 | 46.2 | 85.0 | – | – |
| policy | 0.002274 | 16.2 (9.7–25.8) | 100.0 | 82.5 | 100.0 | 30 | step 31: update x0.1 for 120 parameters |
| agent | 0.01667 | 21.2 (13.7–31.4) | 97.5 | 72.5 | 88.3 | 30 | step 31: lr 0.01 -> 0.0002 (scheduler base rate rescaled in 1 scheduler(s)) |
