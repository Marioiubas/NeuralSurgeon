# Task: invent 14 new kinds of faults in a training run

You write small programs that damage the training of a tiny network. They will test how a training run can be brought back. Everything is invented and runs on one computer.

**You get** this page and [`anr2_faults.py`](anr2_faults.py): the interface (`Fault`) and four known kinds. Read nothing else of this repository, its history or its documents.

## The training

8 inputs drawn from a standard normal distribution, 3 hidden layers with 128 units each and ReLU, 4 classes: `nn.Sequential(Linear, ReLU, Linear, ReLU, Linear, ReLU, Linear)`. The right class is given by a fixed random network with 64 hidden units.
Adam, learning rate 0.0003, batches of 64, always new data, 2,000 steps, cross-entropy. The loss is about 0.25 at step 1,100. A fault begins somewhere between step 550 and 1,185.

## Rules

1. **14 kinds**, at least three from each group: `data` (examples or classes), `weights` (the network's numbers), `optimizer` (Adam's memory: `step`, `exp_avg`, `exp_avg_sq`), `step` (the gradients or the learning rate of a few steps).
2. None may be one of the four known kinds at another strength or with a small change: learning rate far too high for some steps; all inputs multiplied by one number; units switched off by their bias; `exp_avg_sq` multiplied by one number. The 14 must also differ from each other in what goes wrong, not only in size.
3. Things that could happen in real training (a defect in memory, a broken data file, a wrong conversion, a lost or old part of a saved state, a mistake in a program ...). For each: one sentence saying what it imitates.
4. Three strengths each, from weak to strong, clearly apart. A program will use **the weakest with which the run loses at least 400 steps**, if nothing is done, against the undisturbed run. A kind that never does is dropped. You may train the network yourself to see how much harm a kind does.
5. `of_the_data = True`: the examples themselves are broken, and whoever reads the same examples again meets them again. Then only `batch` may act, on at most 50 steps. Otherwise the fault happens once, on at most 15 steps, and is over; it leaves its trace in the network or the optimizer. A `data` kind can be either.
6. The same `g` gives the same fault: take all randomness from `g`. Change nothing outside the arguments. If a kind needs to remember something between its steps, it has to work it out from its arguments. All weights and all of Adam's memory must stay finite.
7. The first 12 kinds that pass the checks are used, in your order. Mix the groups.

## What to hand in

One file with the 14 classes and `NEW = (First(), Second(), ...)`; `name` in lower case with underscores. The docstring of each class: what it does, and what it imitates. Only `torch` and the standard library.
