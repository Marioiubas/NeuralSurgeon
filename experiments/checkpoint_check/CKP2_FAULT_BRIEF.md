# Task: invent 14 new kinds of faults in a training run

You write small programs that damage the training of tiny networks. They will test how damage in a training run can be recognised. Everything is invented and runs on one computer.

**You get** this page and [`ckp2_faults.py`](ckp2_faults.py): the interface (`Fault`, and the helpers `layers`, `hidden`, `symbols`, `some`, `hit`) and 32 known kinds. Read nothing else of this repository, its history or its documents.

## The training

Every run has its own world, drawn at random, from one of three families:

| Family | Examples | Network |
|---|---|---|
| `connected` | 8, 16 or 32 numbers from a standard normal distribution; 2, 4 or 10 classes given by a fixed random network | 2 to 4 hidden layers with 64 to 256 units: `Linear, act, Linear, act, ..., Linear` |
| `convolution` | images of 1 × 8 × 8 normal numbers; 2, 4 or 10 classes, likewise | 2 or 3 layers `Conv2d(3 × 3), act` with 8 to 32 channels, in half of the worlds with `BatchNorm2d`, one `MaxPool2d`, then `AdaptiveAvgPool2d(2), Flatten, Linear` |
| `transformer` | sequences of 16 symbols out of 8, 12 or 16; the next symbol hangs on the last two, with chance | `Embedding` of symbols and places, 1 to 3 blocks of width 16 to 32 (`LayerNorm`, one `Linear` for query, key and value, two heads, `Linear`; `LayerNorm`, `Linear, act, Linear`), `LayerNorm`, `Linear` |

ReLU, GELU or tanh. Adam or AdamW, in half of the worlds with gradients clipped to a total size of 1. Batches of 16 to 128. Learning rate 0.0001 to 0.002, constant, warm-up then falling, or falling at one step. Always new data, 2,500 steps, cross-entropy. A fault begins at a random step between 701 and 1,450.

## Rules

1. **14 kinds**, at least three from each group: `data` (examples or classes), `weights` (the network's numbers), `optimizer` (Adam's memory: `step`, `exp_avg`, `exp_avg_sq`), `step` (the gradients or the learning rate of some steps).
2. None may be one of the 32 known kinds at another strength or with a small change. The 14 must also differ from each other in what goes wrong, not only in size.
3. Things that could happen in real training. For each: one sentence saying what it imitates.
4. Three strengths each, from weak to strong, clearly apart; all three are used equally often. The weak one may do almost no harm. The strong one should cost a run several hundred steps in most worlds. You may train networks yourself to see how much harm a kind does.
5. The fault happens once, on at most 50 steps in a row, and is over. It leaves its trace in the network or the optimizer. At least one number of the network or the optimizer must be different afterwards, in every world and at every strength.
6. The same `g` gives the same fault: take all randomness from `g`. Change nothing outside the arguments. If a kind needs to remember something between its steps, it has to work it out from its arguments.
7. **Every kind must work in every world of all three families,** with the same idea. Where symbols need another form than numbers, write both. All weights and all of Adam's memory must stay finite. Labels stay between 0 and classes - 1, symbols too, and shapes stay as they are.
8. The first 12 kinds that pass the checks are used, in your order. Mix the groups.

Include kinds that are hard to notice as well as kinds that are easy to notice.

## What to hand in

One file with the 14 classes and `NEW = (First(), Second(), ...)`; `name` in lower case with underscores. The docstring of each class: what it does, and what it imitates. Only `torch` and the standard library.
