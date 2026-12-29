//! What a worker with a language model writes down so that another one can go on (`B6B_REGISTRATION.md`, section 3).
//!
//! No event and no truth about the business. Every function is called with the run locked (`Worker::locked`).

use bizlab_log::{Body, Event};
use postgres::Transaction;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::engine::Engine;
use crate::store::StoreError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Part {
    /// What the model wrote, before anything is done with it.
    Answer,
    /// What the tools and the customer said to it.
    Results,
}

impl Part {
    fn name(self) -> &'static str {
        match self {
            Self::Answer => "answer",
            Self::Results => "results",
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Entry {
    pub episode: String,
    pub step: i64,
    pub part: Part,
    pub prompt_sha256: Option<String>,
    pub body: Value,
}

/// Writes the entry if `lease` is still the ticket's newest, and says whether it did. `always` is planted fault K4.
pub fn write(
    engine: &Engine,
    tx: &mut Transaction<'_>,
    run: &str,
    (ticket, lease): (&str, i64),
    entry: &Entry,
    always: bool,
) -> Result<bool, StoreError> {
    let mine = engine.state.tickets.get(ticket).is_some_and(|t| t.lease == lease);
    let (episode, step, part) = (&entry.episode, &entry.step, entry.part.name());
    if !mine && !always {
        tx.execute(
            "insert into notebook_refused (run, episode, step, part, lease) values ($1, $2, $3, $4, $5)",
            &[&run, episode, step, &part, &lease],
        )?;
        return Ok(false);
    }
    let body = entry.body.to_string();
    tx.execute(
        "insert into notebook (run, episode, step, part, lease, after_seq, prompt_sha256, body)
         values ($1, $2, $3, $4, $5, $6, $7, $8)",
        &[&run, episode, step, &part, &lease, &engine.state.seq, &entry.prompt_sha256, &body],
    )?;
    Ok(true)
}

/// Everything that was written for the episode, in order.
pub fn read(tx: &mut Transaction<'_>, run: &str, episode: &str) -> Result<Vec<Value>, StoreError> {
    let rows = tx.query(
        "select json_build_object('step', step, 'part', part, 'lease', lease, 'after_seq', after_seq,
                                  'prompt_sha256', prompt_sha256)::text, body
         from notebook where run = $1 and episode = $2 order by step, part",
        &[&run, &episode],
    )?;
    let parse = |text: &str| serde_json::from_str::<Value>(text).map_err(|e| StoreError::Format(e.into()));
    rows.iter()
        .map(|r| {
            let mut row = parse(r.get(0))?;
            row["body"] = parse(r.get(1))?;
            Ok(row)
        })
        .collect()
}

/// How many questions of employees the customer has already answered on this ticket.
pub fn answered(tx: &mut Transaction<'_>, run: &str, ticket: &str) -> Result<i64, StoreError> {
    let row = tx.query_one(
        "select count(*) from events where run = $1 and ticket = $2 and type = 'message_posted'
         and line::json -> 'payload' ->> 'kind' = 'question'",
        &[&run, &ticket],
    )?;
    Ok(row.get(0))
}

/// What the customer said to the question that was given under this key.
pub fn said_to(tx: &mut Transaction<'_>, run: &str, key: &str) -> Result<Option<String>, StoreError> {
    let row = tx.query_opt(
        "select line from events where run = $1 and seq = 1 +
         (select seq from events where run = $1 and command_key = $2 and is_main)",
        &[&run, &key],
    )?;
    let Some(row) = row else { return Ok(None) };
    Ok(match Event::parse(row.get(0))?.body {
        Body::MessagePosted { text, .. } => Some(text),
        _ => None,
    })
}
