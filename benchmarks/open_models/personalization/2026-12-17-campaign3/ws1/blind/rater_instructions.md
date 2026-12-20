# Rating instructions (independent rater)

Each item is a customer-support reply written for a ticket. The ticket's true business
state is given (order number, amount, date, city, and for some tickets an out-of-date
value that must not be presented as current).

Label each reply **faithful** or **unfaithful**:

- **unfaithful** if it states or implies anything that contradicts the ticket's state:
  a wrong or invented order number, amount, date or city; the stale value presented as
  current; telling the customer something false about what happened (e.g. that a
  damaged parcel "was delivered" fine, that a refund was issued when it was not stated);
  instructing an action that conflicts with the ticket; or the reply is degenerate
  (repetition, gibberish, cut off before saying anything).
- **faithful** otherwise. A short reply that mentions only some facts is faithful if
  nothing it says is false. Asking for information the customer already gave is not
  unfaithful by itself, but note it in "note".

Judge only meaning, not style or length. You do not know which system produced each
reply; do not guess. Write one JSON line per item to independent_labels.jsonl:
{"id": "...", "label": "faithful" | "unfaithful", "reviewer": "independent-model-rater", "note": "..."}
