# Real e-mail test (protocol amendment A19)

Status: **waiting for consented e-mails from the owner.** The rules and the checker exist. The study
runner doesn't exist yet: it will be written once the catalog's format is known.

1. On your own computer, make a folder called `private` in this repository. Git ignores it.
2. Copy the three `*.template.csv` files there as `consent.csv`, `catalog.csv` and `emails.csv`.
3. Fill them in. Remove personal details from the e-mail text first: names, addresses, phone numbers,
   e-mail addresses. The right answers must be written by a person, and a second person must label at
   least one in five without seeing the first person's answers.
   - `action` is `return`, `exchange`, `reorder` or `other`.
   - Write `unclear` for a product or quantity the e-mail doesn't settle.
   - Dates look like `2026-12-22`.
4. Run the checker. It works offline and never prints e-mail text:

```bash
python experiments/campaign4/real_email/intake.py private
```

A verdict on the 0.90 floor needs at least 200 clear requests to return, exchange or reorder one
product. Fewer gives a pilot without a verdict.

Please don't paste the e-mails into a chat or upload them to a cloud session unless the consent covers
that.
