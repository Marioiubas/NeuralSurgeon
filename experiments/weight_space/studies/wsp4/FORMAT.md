# Invented company facts: format for the author

You write 50 invented facts about 50 invented companies, with questions about them. They will be used to test how well a small language model keeps new facts. Everything is fictional. Write one file, `facts.json`, and a check, `check.py`.

```json
{
 "schema": "wsp4-facts/v1",
 "kinds": {"<name>": {"main": "... {s} ...", "construct": ["...", "...", "...", "..."], "test": ["...", "...", "...", "..."]}},
 "facts": [{"id": "f01", "set": "A", "subject": "...", "kind": "<name>", "answer": "...", "use": {"question": "...", "answer": "..."}}],
 "counterexamples": ["..."],
 "others": ["..."],
 "statements": ["..."]
}
```

## Kinds of questions

Five kinds. **None of these**: city or place of the head office, chief executive, best-selling product, year of founding, opening hours of the support line. Choose five others that differ from each other, for example a person in another role, a price, a colour, a material, a country, a length of time, a partner. At least one kind has numbers as answers, at least one has names of people, at least one has a single common word.

Each kind has nine wordings: `main`, four in `construct`, four in `test`. In all of them:

- `{s}` occurs exactly once and is not the first thing in all of them. At least three words follow or stand around it that show what is asked.
- The text stops exactly where the answer has to come, without a space at the end. "text + space + answer" must be a natural sentence for every answer of that kind.
- Two or three of the nine have the form `Q: ...\nA: ...`, at least one of them in `construct` and one in `test`.
- The wordings in `test` are **really different** from `main` and `construct`: other verbs and another build of the sentence, not only another order. No four words in a row (without `{s}`) of a test wording occur in `main` or `construct`. Someone who speaks English well has to understand each without the others.

## Facts

- `f01` to `f50`; the first 25 in set `A`, the others in set `B`. Every set has five of each kind, in mixed order.
- Every company has exactly one fact. Names have two or three words, are invented, and all differ in their first word. At least 15 share their last word with another company (for example two "... Logistics"). No real company as far as you know.
- `answer`: one to four words, at most 30 characters, letters, digits, spaces and simple signs. It starts with a letter or a digit. No answer is what one would guess from the name. Within a kind and set all answers differ, and at most two within a kind start with the same word.
- `use`: a question that has only one right answer **if one knows the fact and something generally known**, in the same form (it stops where the answer has to come, contains the company's name, does not contain the answer of the fact). Example for a country: `"The capital of the country where {name} buys its wood is"`. The answer must not be the answer of the fact. At least 25 facts have one; for the others `null`.

## Other lists

- `counterexamples`: 24 further company names. `others`: 12 further company names. Same style, all different from each other and from the companies with facts, also in the first word. In both lists, at least a quarter share their last word with a company that has a fact.
- `statements`: 40 beginnings of generally known, simple facts ("The capital of Belgium is"), stopping where the answer has to come. Not about invented companies. Wide variety: geography, science, language, history, everyday life, arts. At most 8 of one build.

## Check

`python check.py facts.json` uses the standard library only, checks every rule above that a program can check, prints how many rules ran and how many failed, and ends with an error code if one failed. It also prints counts only: kinds, words per answer, shared last words.
