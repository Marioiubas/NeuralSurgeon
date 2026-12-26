# Weight-space programming: the code

A program, not training, writes or changes the weights of a network. Plan and limits:
[docs/research/WEIGHT_SPACE_PROGRAMMING_WORKSTREAM.md](../../docs/research/WEIGHT_SPACE_PROGRAMMING_WORKSTREAM.md).

| File | What it does |
| --- | --- |
| `program/wsp_tensors.py` | Strict, bounded reader and writer for a part of the safetensors format. Standard library only |
| `program/wsp_patch.py` | Checks a weight program against its spec, applies it to a copy, writes the evidence, replays it. Standard library only |
| `circuit/wsp_writer.py` | WSP-0: writes and repairs networks of two layers with ordinary algorithms |
| `circuit/wsp_run.py` | WSP-0: gives tasks to the writer and patches to the executor |
| `circuit/wsp_score.py` | WSP-0: scores the networks. Shares no code with the writer or the executor |
| `circuit/wsp_recheck.py` | WSP-0: runs the networks again with the task author's evaluator |
| `studies/wsp1/FORMAT.md` | WSP-1: format of the hidden networks, for their author |
| `studies/wsp1/wsp1_net.py`, `wsp1_run.py` | WSP-1: networks, prompts and answers; asks a language model without tools |
| `studies/wsp1/wsp1_score.py`, `wsp1_recheck.py` | WSP-1: rule check, baselines and score; the same verdicts with the author's evaluator |
| `studies/wsp1/wsp1_dev.py` | WSP-1: practice networks, not part of the study |
| `TASK_FORMAT.md` | The format of the tasks, written before any of them |

Tests: `tests/test_weight_space.py`, `tests/test_wsp1.py`. No language model is used in WSP-0, so its results say nothing about one. In WSP-1
a model only reads; it writes no weights.
