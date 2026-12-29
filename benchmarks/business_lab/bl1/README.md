# BL-1: conversations and sheets for the readers

Status: **read by AI sessions, not by people.** The answers of the AI sessions are in `ai_review/`
(amendment A2). The sheets here are for people and are still empty; an AI may not fill them in. All
texts are synthetic. Results so far:
[`BL1_RESULTS.md`](../../../docs/research/business_lab/BL1_RESULTS.md).

| Path | Content |
|---|---|
| `ai_review/` | what the AI sessions read, their answers, the key and the result |
| `packet1/` | 40 conversations per language, for people. **Comes first** |
| `packet2/` | 80 more per language. Optional |
| `test/` | raw outputs of the test, seed 102 |
| `dev/` | raw outputs of the development rounds, seed 101 |
| `summary.json` | hints, time and tokens |

**To the owner.** Send a reader only their sheet: `review_en`, `review_de` or `review_el`, as `.xlsx`
or `.csv` (same content). Don't send `key.json` or a link to this folder: they say which model wrote
what.

**To the reader.** The customers are played by computer programs. Please judge only what the
CUSTOMER writes.

1. Fill in the three rows about yourself: name or initials, how well you know the language, and
   whether you answered everything yourself without AI tools. Your initials are enough.
2. For each conversation, the second column says what the customer was told. Then answer:
   - `right_language_yes_no`: is everything the customer writes in the right language? Product names
     may differ.
   - `keeps_goal_yes_no`: does the customer keep to what they were told, without contradicting it,
     changing it or speaking as the shop? Leaving something out is fine.
   - `natural_1_to_5`: 1 = no person would write this, 5 = a person could have written this.
3. `comment` is optional. Please don't change the other columns.

**Checking returned sheets** (one language at a time; needs `openpyxl` for `.xlsx`):

```bash
python experiments/business_lab/customers/customer_packet.py check benchmarks/business_lab/bl1/packet1 FILLED.xlsx
```

It refuses incomplete sheets, changed conversations, and readers who are not fluent or used AI tools.
This repository is public: don't commit a filled sheet with a reader's name without their consent.
