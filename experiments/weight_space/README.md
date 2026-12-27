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
| `studies/wsp2/FORMAT.md` | WSP-2: format of the hidden tasks, for their author |
| `studies/wsp2/wsp2_net.py`, `wsp2_run.py` | WSP-2: networks, patches through the executor, prompts; asks a language model for a change |
| `studies/wsp2/wsp2_solve.py`, `wsp2_search.py` | WSP-2: two ordinary programs for the same tasks; the second is general and strong |
| `studies/wsp2/wsp2_score.py`, `wsp2_recheck.py` | WSP-2: rule check, controls and score; the same verdicts with the author's evaluator |
| `studies/wsp2/wsp2_dev.py` | WSP-2: practice tasks, not part of the study |
| `studies/wsp3/FORMAT.md` | WSP-3: format of the hidden tasks, for their author |
| `studies/wsp3/wsp3_net.py`, `wsp3_run.py` | WSP-3: changes through the executor, prompts, what an answer says; asks a language model |
| `studies/wsp3/wsp3_scan.py` | WSP-3: the ordinary program: exact scan of all single numbers, search for three |
| `studies/wsp3/wsp3_score.py`, `wsp3_recheck.py` | WSP-3: rule check and score; the same verdicts with the author's evaluator |
| `studies/wsp3/wsp3_dev.py` | WSP-3: practice tasks, not part of the study |
| `studies/wsp4/FORMAT.md` | WSP-4: format of the hidden facts, for their author |
| `studies/wsp4/wsp4_model.py`, `wsp4_circuit.py` | WSP-4: first choices of a real model; new neurons in its last layer by least squares, and the way back |
| `studies/wsp4/wsp4_practice.py`, `wsp4_run.py` | WSP-4: practice facts and choice of the constants; the run of all arms |
| `studies/wsp4/wsp4_score.py`, `wsp4_recheck.py`, `wsp4_after.py` | WSP-4: score; the same criteria counted another way; what was looked at after the run |
| `TASK_FORMAT.md` | The format of the tasks, written before any of them |

Tests: `tests/test_weight_space.py`, `tests/test_wsp1.py`, `tests/test_wsp2.py`, `tests/test_wsp3.py`, `tests/test_wsp4.py`. No language model is used in WSP-0, so its results say nothing about one. In WSP-1
a model only reads; it writes no weights. In WSP-2 and WSP-3 it proposes a change as data; the executor applies it to a copy of a small constructed network.
WSP-4 edits a real language model in memory, never its file; an ordinary program does it, and no language model is asked to program. Its result is negative.
