# Task format of WSP-0

Two files, both strict JSON. The writer gets only `tasks.json`.

## The network

Two layers, `y = W2 · relu(W1 · x + b1) + b2`. `x` has `n` entries, each 0 or 1 (2 ≤ n ≤ 8). At most 32 hidden units and 4 outputs.
All numbers are 32-bit floats, and the network is run in 32-bit floats: each unit adds its products in the order of the index and then the bias.

An output **means** 1 if its value is within 1/1024 of 1, and 0 if it is within 1/1024 of 0. Any other value is wrong. Networks that are given are already
crisp in this sense, before and after the fault, for every output.

```json
"network": {"n": 6, "W1": [["0x1.0p+0", "..."], "..."], "b1": ["..."], "W2": [["..."], "..."], "b2": ["..."]}
```

`W1` is a list of hidden units with `n` weights each; `W2` is a list of outputs with one weight per hidden unit. Numbers are strings
as Python's `float.hex()` gives them and must be exact 32-bit floats.

## Formulas

Nested lists over the inputs: `["x", i]`, `["not", f]`, `["and", f, ...]`, `["or", f, ...]`, `["xor", f, g]`, `["atleast", k, f, ...]`, `["const", 0]`.
Inputs are counted from 0.

## `tasks.json`

```json
{"schema": "wsp0-tasks/v1", "tasks": [
  {"id": "t001", "request": "write", "n": 6, "wanted": [f, ...], "max_hidden": 32},
  {"id": "t002", "request": "repair", "network": {...}, "output": 0, "wanted": f, "surface": ["W2"], "max_changed": 4}
]}
```

- **write:** make a network with these outputs, with at most `max_hidden` hidden units.
- **repair:** change the network so that output `output` computes `wanted`. All other outputs are protected: their values must stay bit-identical on all inputs.
  Only the tensors in `surface` may change (`W1`, `b1`, `W2`, `b2`), and at most `max_changed` numbers in all. The network may already be right.

A task must give away nothing about its answer: no other keys, and ids in random order that say nothing about the kind.

## `truth.json`

```json
{"schema": "wsp0-truth/v1", "tasks": [
  {"id": "t002", "kind": "repairable", "family": "missing-condition", "tables": ["0110..."], "why": "..."}
]}
```

- `tables`: for each output a string of `2^n` characters. Position `p` is the input with `x[i] = (p >> i) & 1`. For `write`: all wanted outputs. For `repair`: all
  outputs as they should be after the repair, the protected ones as they are.
- `kind`: `write`, `repairable`, `no-fault`, `impossible` (no patch within the surface and the number can do it; `why` gives the proof), or
  `unsupported` (the network breaks a rule of this format: not finite, wrong shape, an additional layer, ...). For the last two `tables` is `null`.
- For `repairable`, `max_changed` must be reachable: the author knows a patch with that many changes. At most 4 if the surface is only `W2` and `b2`.
