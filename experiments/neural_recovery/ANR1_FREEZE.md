# ANR-1: what is frozen, and where the hidden seeds come from

Part of the freeze commit of [`ANR1_REGISTRATION.md`](ANR1_REGISTRATION.md), sections 5 and 11. Frozen **in this commit**: `anr1.py`, `anr1_judge.py`, `anr1_recount.py`, `neuralsurgeon/`, and
[`config.json`](../../benchmarks/neural_recovery/anr1/config.json). Python 3.13.18, torch 2.16.0+cpu, NumPy 2.5.3. Everything is invented; it says nothing about large training runs.

**Practice.** The learning task passed both checks on fresh seeds: the loss falls by another 10.7% after step 1,500, and other data change the result by 20 steps (median). Strengths by the registered rule: learning rate ×100, inputs ×50, half of the
units dead, Adam's memory ×100. Recording changes nothing (V2, [`recorder.json`](../../benchmarks/neural_recovery/anr1/recorder.json)).

Two complete practice seeds (205, 206) were run to test the programs, and their results were seen. Nothing was changed after that. They showed only that the checks V1, V3, V4 and V5 work: no fault found, 100 lost steps counted twice without a difference.

## The seeds

The Go checksum database had 75,062,824 records when this was written. The seeds come from level-0 hash tile **293218**, which will hold records 75,063,808 to 75,064,063. None of them exists yet:

```bash
curl -sS https://sum.golang.org/tile/8/0/x293/218 -o tile
```

Seed i (1 to 30) = first 8 hexadecimal digits of SHA-256(`anr1|<this commit>|<SHA-256 of the 8,192 bytes of the tile, in hexadecimal>|i`), read as a number. Seeds 1 to 15 are part 1, 16 to 30 part 2.

## The run

```bash
OUT=benchmarks/neural_recovery/anr1
printf '%s\n' SEEDS | xargs -P4 -n1 python experiments/neural_recovery/anr1.py run $OUT
python experiments/neural_recovery/anr1_judge.py names $OUT SEEDS_1_TO_15      # committed before part 2 is judged
python experiments/neural_recovery/anr1_judge.py test $OUT SEEDS_16_TO_30
python experiments/neural_recovery/anr1_recount.py $OUT ALL_SEEDS
```

`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`. The raw files of a part are committed before they are counted. Part 2 starts after the names of part 1 are committed.
