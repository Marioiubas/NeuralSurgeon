# Task: invent 14 new kinds of faults in a training run

You write small programs that damage the training of a tiny network. They will test how damage in a training run can be recognised. Everything is invented and runs on one computer.

**You get** this page and [`ckp1_faults.py`](ckp1_faults.py): the interface (`Fault`, `layers`) and 18 known kinds. Read nothing else of this repository, its history or its documents.

## The training

Every run has its own world, drawn at random: 8, 16 or 32 inputs from a standard normal distribution; 2, 4 or 10 classes given by a fixed random network; 2, 3 or 4 hidden layers with 64, 128 or 256 units; ReLU, GELU or tanh: `nn.Sequential(Linear, act, Linear, act, ..., Linear)`. Adam or AdamW, batches
of 32, 64 or 128, learning rate 0.0001, 0.0003 or 0.001, constant or falling. Always new data, 2,500 steps, cross-entropy. A fault begins at a random step between 701 and 1,450.

## Rules

1. **14 kinds**, at least three from each group: `data` (examples or classes), `weights` (the network's numbers), `optimizer` (Adam's memory: `step`, `exp_avg`, `exp_avg_sq`), `step` (the gradients or the learning rate of some steps).
2. None may be one of the 18 known kinds at another strength or with a small change. The 14 must also differ from each other in what goes wrong, not only in size.
3. Things that could happen in real training. For each: one sentence saying what it imitates.
4. Three strengths each, from weak to strong, clearly apart; all three are used equally often. The weak one may do almost no harm. The strong one should cost a run several hundred steps in most worlds. You may train networks yourself to see how much harm a kind does.
5. The fault happens once, on at most 50 steps in a row, and is over. It leaves its trace in the network or the optimizer. At least one number of the network or the optimizer must be different afterwards, in every world and at every strength.
6. The same `g` gives the same fault: take all randomness from `g`. Change nothing outside the arguments. If a kind needs to remember something between its steps, it has to work it out from its arguments.
7. Every kind must work in every world. All weights and all of Adam's memory must stay finite.
8. The first 12 kinds that pass the checks are used, in your order. Mix the groups.

Include kinds that are hard to notice as well as kinds that are easy to notice.

## What to hand in

One file with the 14 classes and `NEW = (First(), Second(), ...)`; `name` in lower case with underscores. The docstring of each class: what it does, and what it imitates. Only `torch` and the standard library.
