# Format of a practice business

You invent one small business and the messages people send to it. A computer program will answer the messages later. Your reply is **one JSON object and nothing else**. Everything is invented: no real firms, no real people.

```json
{
  "name": "short name of the business",
  "rules": "the page of rules, as one string with line breaks",
  "tables": {"TABLE": [{"COLUMN": "value"}]},
  "commands": [{"name": "book", "about": "one sentence", "args": {"ARG": {"type": "integer", "about": "one sentence"}}}],
  "fields": [{"name": "FIELD", "type": "text", "values": ["a", "b"], "about": "what it means, and when it is null"}],
  "examples": [{"id": "x01", "language": "en", "from": "M-07", "received": "2031-05-14T09:30", "text": "...", "fields": {"FIELD": "a"}, "intended": "command"}],
  "messages": [{"id": "m01", "language": "de", "from": "M-12", "received": "2031-05-14T10:05", "text": "...", "fields": {"FIELD": null}, "intended": "not_allowed"}]
}
```

## The answer to a message

For every message exactly one answer is right: **one command with its arguments**, or `not_allowed` (the rules forbid it), or `not_decided` (the rules do not say). There is no asking back and no second command.
You do **not** write the answer down. Two programmers who never see your messages each write a program from your rules, tables, commands and field list. It gets the fields of a message, its `from` and `received`, and the tables. **If the two programs differ, the message is thrown away.** So the rules have to be exact.

## Rules

- 350 to 550 words of ordinary English, as an owner would write them for a new employee. At least 10 rules, with numbers, deadlines, groups of people, exceptions, and at least two places where one rule has priority over another. Say which one.
- They must differ from what every shop does. Somebody who only guesses what is usual should be wrong often.
- Say how days and times are counted (is the last day included? do weekends count?), how amounts are rounded, and what happens at the exact limit.
- **Say near the end for which kinds of request the rules decide, and that everything else is not decided.** Give the borders clearly, but do not list what is missing.
- If a request is broken by two rules, the answer is still just `not_allowed`.
- Say which command belongs to what, and how every argument is found.

## Tables

2 to 4 tables, together 25 to 60 rows, with at most 6 columns. One of them lists the people; `from` is their number. Values are texts, whole numbers, true/false or null. Dates are `YYYY-MM-DD`, times `HH:MM`, dates with time `YYYY-MM-DDTHH:MM`.
Names of things are in English. Some things should be easy to confuse, as in real life (two ladders of different length, two courses with the same teacher).

## Commands

3 to 6 commands with 1 to 4 arguments each. Types: `text`, `integer`, `boolean`, `date`, `time`. Arguments are ids from the tables, numbers, dates or fixed words, **never free text**.

## Fields

The bridge between language and rules: 4 to 9 fields that together hold everything in a message that can matter. Types as above; give `values` if only certain words are possible. Every field can be `null` ("not said").
- **A field holds what the person said or clearly meant, never a conclusion from the rules.** Good: `days_late: 3`. Bad: `fee_applies: true`.
- Things from the tables are given by their id. Which one is meant has to follow from the message and the tables, together with `from`.
- Dates are given as dates, although people write "next Tuesday". Explain in `about` how such words are counted, from `received`.
- One field says what the person wants. It needs a value for "something else" that covers what the rules do not decide.
- Somebody who reads only the message, the tables and your field list must arrive at exactly your values. If two readings are possible, change the message.

## Messages: 40, and 8 examples of the same kind

- Ids `m01` to `m40` and `x01` to `x08`. Messages: 14 `en`, 13 `de`, 13 `el`. Examples: 3 `en`, 3 `de`, 2 `el`. `from` is a person in the tables.
- `intended` is `command`, `not_allowed` or `not_decided`: what you were aiming at. At least 7 of the 40 messages are `not_allowed`, at least 7 `not_decided`. Use every command.
- **A list of search words must not be enough to understand them.** They are written by 40 different people: some short, some rambling, some annoyed, with typing errors, without accents, with a story around the actual matter. Say the same wish in different ways, often indirectly ("the thing is
  still in my garage, and on Friday we are away" for a wish to keep it longer). Mention things that do not matter: other days, other numbers, things that somebody else has. Refuse, correct or take back something within the message ("Tuesday, no, Wednesday"). Describe things instead of naming them. Write numbers as words.
- German and Greek messages are written as people there write, not translated. Between them there are no copies of the same message.
- Still, a careful human reader is sure what is meant. **Hard to search, easy to understand.**
- Spread them over all rules. For at least 10 messages the result turns on a limit, a deadline or an exception, and for at least 5 on two rules together.

Before you answer, go through every message yourself: read it as a stranger, fill in the fields, and apply the rules as they are written.
