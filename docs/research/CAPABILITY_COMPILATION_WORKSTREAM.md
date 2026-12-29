# Neural capability compilation (NCC): plan and review

Date: 2026-12-27. Status: **the pilot failed on its compiler in two attempts; its question is not answered** ([results](../../experiments/capability_compilation/PILOT_RESULTS.md)). **A new design that compiles in small steps is registered, not built** ([`STEPS_REGISTRATION.md`](../../experiments/capability_compilation/STEPS_REGISTRATION.md), 2026-12-29); everything after it is proposed. The direction is the owner's; this page checks it against published work and
against what this repository has already measured.

**The question:** given a description of a business task, can a program decide by itself which parts need a language model and which are ordinary code, so that a small
model with that code does the task better and more cheaply than a larger model that acts freely? **The aim is a trustworthy answer, not a yes.**

## In short

1. **The idea is sound, and it is not new.** Several papers of 2025 and 2026 compile a task into code with few model calls. Building one more compiler is no contribution.
2. **Our lab cannot test it today.** Nine search patterns without any model do 429 of 440 tickets of B5 right, as many as a perfect reader, and more than the 4B model (418). A good compiler would find that no model is needed, and would be right.
3. **"Cost per correct outcome" alone picks the wrong winner.** It has to come with a floor for correctness and a price for wrong actions.
4. **What seems open** is whether compiling carries over to businesses with other *rules*, what happens when the description leaves something undecided, and whether the result survives a crash.
5. **First step: tasks whose language needs a model.** Then a small pilot that can stop the whole line cheaply.

## What is already published

Read for this plan: abstracts of all, the full text of the first only. "Not found" below means not found in these.

| Work | What it shows | What it leaves open for us |
|---|---|---|
| [FlashScript, 2610.33876](https://arxiv.org/abs/2610.33876) | an agent's run becomes a program with typed model calls: right in every run on 120 tasks, about 70 times fewer input tokens, 108 of 108 new instances of the *same* templates | other templates and other rules; writing the program is not counted as a cost in its table |
| [SkillCompiler, 2610.39508](https://arxiv.org/abs/2610.39508) | decides for each operation whether it becomes code or stays with the model; five benchmarks, six model families | whether the result survives a crash |
| [Compiled AI, 2604.05150](https://arxiv.org/abs/2604.05150) | generates the code once; pays off after about 17 calls in one task | its function-calling task uses no model at all when it runs |
| [PlanCompiler, 2604.13092](https://arxiv.org/abs/2604.13092) | typed plan, static check, then code: 278 of 300 against 202 and 187 for free code generation | structured data only |
| [NOMOS, 2610.11030](https://arxiv.org/abs/2610.11030), [ToolGuard, 2507.16459](https://arxiv.org/abs/2507.16459) | written policies become checks before each tool call. In NOMOS a 26B model as compiler was not significantly worse than hand-written rules | they stop wrong calls and do not do the task |
| [TraceCompiler, 2608.02680](https://arxiv.org/abs/2608.02680) | refuses to compile when an irreversible step is under-determined | says itself that compile cost is not measured |
| [Practical agentic systems, 2606.00189](https://arxiv.org/abs/2606.00189) | fixed workflows made by hand are generally cheaper and more accurate than planning at run time; learned ones generally beat those | |
| [DRIP-R, 2605.07699](https://arxiv.org/abs/2605.07699) | on unclear shop policies, strong models disagree with each other | such cases must be labelled as undecided, not scored as right or wrong |

## What we have measured ourselves

**Splitting by hand already works here.** From [B5](business_lab/B5_RESULTS.md), computing time per right ticket:

| | Right, same 60 tickets | CPU-seconds per right ticket |
|---|---:|---:|
| 4B, chooses every step | 53 | 319 (over its 60) |
| 4B only reads, fixed code does the rest | 57 (not distinguished from 53) | 41 (over all 440) |
| 1.5B only reads, the same code | 43 | 21 (over all 440) |

- The smallest system is the cheapest per right ticket **and** the least right of the three. This is why cost alone must not decide.
- The last two figures spread the measured time over the tickets that are right with the guard. All three were measured in batches, and on different numbers of tickets.
- That workflow was written by us, with full knowledge of the shop. **Nothing about it was automatic.**

**And no model is needed for these customers.** The scripted customers write from about a dozen fixed sentences per language. [`no_model_reader.py`](../../experiments/capability_compilation/no_model_reader.py) reads all 440 tickets
exactly like the perfect reader ([result](../../benchmarks/capability_compilation/no_model_reader.json)). Its patterns were written with the sentences in view. A compiler that sees a few dozen messages would see most of them too. This does not change B5's comparisons between
models, but it limits what they say about the need for one.

## The proposed milestones

| | Milestone | What is there already | Recommendation |
|---|---|---|---|
| NCC-0 | specification and identity | `neuralsurgeon.intervention/v1`, content-addressed store, promotion contract | a small addition: the program is one more artifact with a digest. No second registry |
| NCC-1 | automatic split into model and code | published several times | **do it, as a test and not as a product** (below) |
| NCC-2 | from examples | published | an arm of NCC-1: rules only, or rules and examples |
| NCC-3 | routing between models and code | the guard and fixed workflow of B5, by hand | an arm of NCC-1: the program may name the model for each call |
| NCC-4 | unseen businesses | not found for other rules | **this is the main question and belongs into NCC-1**, not after it |
| NCC-5 | persistent, recoverable | the notebook of B6b, by hand; B6c, which it survived | later: does a *compiled* program survive the failures of B6c without being told how? Not found elsewhere |
| NCC-6 | improves itself by verified evaluations | | only with fresh tasks for each round and a person's approval. Choosing on tasks already seen is what our rules forbid, and nothing promotes itself |
| NCC-7 | hardware | WS3 (int8, bf16) | after a useful program exists |
| NCC-8 | distributed | B6, B6b, B6c | later |
| NCC-9 | learned compilers | | on hold: needs permission to train |

## First study, to be registered separately

**Tasks.** About 24 invented small businesses with **different rules**, not only other products. Each has one page of rules in ordinary words, a few tables, a list of allowed commands and 40 requests in free text, in English, German and Greek. For each request one command is right, or
"not allowed", or "the rules do not say". Separate AI sessions write rules and requests; they see only a format page. Two more write a reference program each, without seeing the other's. **A request counts only if both programs agree.** Where they do not, the rules are unclear, and that is reported.
This does not replace A19.

**The requests must need a model.** Before anything else runs, the compiler is asked for a program without model calls. If that is as good as the one with them, the language is too easy, and the study stops there.

| Arm | |
|---|---|
| `free` | the 4B gets rules, tables and commands and acts by itself |
| `free-small` | the same with the 1.5B |
| **`compiled`** | the compiler sees the rules and 8 example requests, never the test requests. Its program may call only the 1.5B |
| `compiled-without-model` | the same, no model calls allowed |
| `direct` | the compiler's own model answers every request. **Without this arm, a gain could simply come from a stronger model having written the program** |
| `reference` | the reference program with the 1.5B as reader: what a perfect split would give |

- **Primary:** `compiled` against `free`, right requests, paired **by business**. 960 requests from 24 businesses are 24 independent cases, not 960.
- **Cost:** compiling included, with all failed tries, for 100, 1,000 and 10,000 requests. Not named as a win if more wrong commands are carried out than by `free`.
- **"The rules do not say":** how often each arm acts anyway. Expected to be the weakest point of `compiled`.
- **The 0.90 bar stays** for any words about use. This study can show an advantage and still miss it.

**Pilot first:** 4 practice businesses. It fixes the format and shows whether the language is hard enough. Its tasks are then spent.

**Stops the line:** `compiled` is not better than `free`; or the version without a model is as good; or the gain disappears against `direct` once the cost of compiling is counted at 1,000 requests.

**Isolation:** the compiler must not see this repository, which contains a finished workflow. It runs as in WSP, without tools and without files.

**Needs from the owner:** permission for tokens of a Claude model, for writing the tasks and for compiling. My first estimate, under 1 million output tokens for the pilot and about 4 million for the study, was wrong: the pilot used 1 million without one finished program. There is no new estimate for the study.

## Unchanged

The configuration of record, the 0.90 bar, no fine-tuning, A19, all promotion gates. Facts of a business stay outside the weights.
