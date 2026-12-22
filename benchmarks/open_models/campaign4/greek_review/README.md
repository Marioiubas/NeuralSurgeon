# Greek review packet

Status: **waiting for a person fluent in Greek.** No answer has been filled in, and none may be
filled in by an AI (protocol amendment A18).

**To the owner.** Send only `greek_review.csv` to the reviewer. Don't send `intended.json`: it holds
the meanings we intended, and the review is only useful if the reviewer doesn't see them.

**To the reviewer.** Open `greek_review.csv` in Excel, Numbers, LibreOffice or Google Sheets. The
texts were written by a language model, so expect mistakes.

1. Fill in the first three rows: your name or initials, how well you know Greek, and whether you
   answered everything yourself without AI tools.
2. In each other row, read the Greek text and copy one choice from `choose_one_of` into `answer`. If
   no choice fits, use `other / not clear`.
3. In `natural_greek_yes_no`, write `yes` if a Greek customer or shop would really write it that way.
4. If something is wrong, write better Greek in `correction`. `comment` is optional.
5. Please don't change the `greek_text` column. Save the file as CSV (UTF-8).

**Checking a returned file:**

```bash
python experiments/campaign4/greek_review/packet.py check benchmarks/open_models/campaign4/greek_review FILLED.csv
```

It refuses an incomplete file, or one where the reviewer is not fluent or used AI tools.
