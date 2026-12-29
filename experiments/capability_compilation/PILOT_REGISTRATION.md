# NCC pilot: are the practice tasks fit for a study of compiling?

Date: 2026-12-27. Status: **run on 2026-12-27 and stopped at the token limit, P2 to P4 not measured** ([`PILOT_RESULTS.md`](PILOT_RESULTS.md)). Start and use of tokens were agreed by the owner on 2026-12-27 (plan:
[`CAPABILITY_COMPILATION_WORKSTREAM.md`](../../docs/research/CAPABILITY_COMPILATION_WORKSTREAM.md)). Everything is invented. It says nothing about real customers (A19).

**The pilot does not ask whether compiling is better.** It asks whether the tasks could show it. Above all: does their language need a model? Its four
businesses are spent afterwards.

## 1. The task

A small business has **rules** on one page in ordinary English, some **tables**, and a list of **commands**. A person known by a number writes a message in English, German or Greek. Exactly one answer is right:

- one command with its arguments, or
- `not_allowed`: the rules forbid it, or
- `not_decided`: the rules do not say.

Right means the same name and the same arguments. There is no second message; asking back is not part of the pilot.

## 2. Who writes what

Every writer is a new AI session of the same model as in WSP: one conversation without tools, from an empty folder. Nobody sees this repository.

| | Sees | Writes |
|---|---|---|
| author, one for each business | the format page and a trade | rules, tables, commands, **fields** (what can be read from a message), 40 messages with their fields, and 8 examples |
| two programmers, separately | rules, tables, commands, fields. **No messages** | each a program `fields → answer` |
| reader | fields, tables, the messages. **Not the author's fields** | the fields of each message |
| compiler | rules, tables, commands, the 8 examples with answers | the program that is tested |

**A message counts only if all agree:** both programs give the same answer for the author's fields, and the first program gives it for the reader's fields too. That is the right answer. The author's own opinion about the answer is not asked for.

**Trades:** hiring out tools · a swimming pool with courses · a bicycle workshop · allotment gardens of an association.

**Messages:** 14 English, 13 German, 13 Greek. At least 6 end in `not_allowed` and at least 6 in `not_decided`, by the author's intention. The 8 examples are extra messages.

**Known weakness:** author, programmers, reader and compiler are the same model. What all of them misunderstand in the same way is not noticed.

## 3. Arms

| Arm | |
|---|---|
| `compiled` | the compiler's program. It may ask the 1.5B, at most 4 times for a message |
| `compiled-without-model` | the same compiler, the same examples, no model calls |
| `reference` | the first programmer's program, with the 1.5B filling in the fields |
| `direct` | the compiler's model answers itself, ten messages at a time |
| `free` | the 4B answers by itself, one message at a time. **Only 10 messages of each business**, to measure time |

- **Compiling:** the first version, then at most two corrections. For each the compiler sees what its program answered to the 8 examples, what the 1.5B said to it, and errors. It never sees one of the 40 messages. The last version counts.
- **Programs** run as a user of their own, without network and without the tables of other businesses, 10 s of computing for each message without the time of the model. An error is a wrong answer.
- 1.5B: Qwen2.5-1.5B-Instruct, bfloat16, always the likeliest word. 4B: Qwen3.5-4B, the same. Both as in B5.

## 4. What must hold

| | Criterion, over the messages that count |
|---|---|
| **P1** clear | at least 85% of the 160 messages count, and at least 70% in every business |
| **P2** needs a model | `compiled-without-model` is right on at most 75%, **and** `compiled` is right on at least 10 points more |
| **P3** solvable | `direct` is right on at least 90% |
| **P4** it runs | `compiled` gives a valid answer to at least 95%, right or not |

Always reported, without a criterion: right answers for each arm, business, language and kind of answer; **wrong commands that would have been carried out**; how often each arm acts on `not_decided`; tokens and computing time for each step, with failed calls.

## 5. What follows

| Result | Consequence |
|---|---|
| P1 to P4 hold | the study is registered separately, with new businesses. Its size comes from the spread between businesses seen here, its cost from the measured one |
| **`compiled-without-model` is within 5 points of `compiled` or better** | **the study in this form is not registered.** `reference` and `direct` say why: if `reference` is good, the language is too easy; if not, the 1.5B is too weak a reader |
| P2 missed otherwise | "not shown"; no study without a changed format and a new pilot |
| P1 or P3 missed | the format page is changed; a new pilot with new businesses |
| P4 missed | the program interface is changed; a new pilot |

One pilot, one run. No message, rule or program is corrected after the authors' files are committed. If an author's file breaks the format, the same author is told the error, at most twice; then a new author gets the trade. All tries are kept.
No comparison of `compiled` with `free` is drawn from the pilot, whatever it shows.

## 6. Limits

- **Tokens:** at most 1 million output tokens of the Claude model. The runner stops at 900,000 and reports what is missing.
- Four businesses are four cases. Percentages over 160 messages look more exact than they are.
- "Needs a model" means: this compiler with these 8 examples did not manage without one. A person with more examples might.
- The configuration of record, the 0.90 bar, no fine-tuning, A19 and all promotion gates stay as they are.

## 7. Made more exact while building, before any call

- **Examples count in the same way as messages.** One on which the programs or the reader disagree is left out of the compiler's prompt.
- **A programmer is told technical errors** on the author's fields (kind of error and line, never what the fields were), at most twice. Two programs that give different answers are never told so.
- **All arms see the examples**, not only the compiler: `direct`, `free`, and `reference` with the author's fields.
- **`free`** thinks in a few sentences and then answers, at most 500 tokens. It gets every fourth message.
- **The 1.5B** replies with at most 300 tokens and reads prompts of at most 12,000 characters. Messages are played eight at a time, as in B5.
- **Programs** may use only named modules of Python and no files. That is checked before they run, and they run without network under a user of their own.
- **Limits for one reply:** author 64,000 output tokens, reader 40,000, all others 32,000, thinking included. A cut reply counts as a bad one.
- Code: [`pilot/`](pilot), tested without any model in `tests/test_capability_pilot.py`.
