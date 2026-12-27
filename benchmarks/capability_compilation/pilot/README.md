# Files of the NCC pilot

Registration: [`PILOT_REGISTRATION.md`](../../../experiments/capability_compilation/PILOT_REGISTRATION.md). Everything is invented: people, businesses, messages.

One folder for each business: `business.json` (the author's rules, tables, commands, fields and messages), `programmera.py` and `programmerb.py` (the two reference
programs), `reader.json`, `right.json` (the messages that count and their right answers) and `calls/` (every prompt and reply, failed ones too). In these copies the identifier of the writers' model is replaced by "writer model"; nothing else is changed.

`second/`: the only call of the second attempt. `outcome.json`: what was measured and what was not. `stopped/`: entries of a step that was started by mistake after the compiler had failed; not counted.
