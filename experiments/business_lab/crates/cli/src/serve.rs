//! Lets another program play the customer, and later the employee, one JSON object per line.
//!
//! The program never gets the goal. It gets a customer's card, what the employee's tools
//! return, and at the end the score.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, Write};

use bizlab_engine::{Command, Engine, Session};
use bizlab_eval::{Audit, score};
use bizlab_log::{Event, Goal, Resolution, Role};
use bizlab_world::MANAGER;
use bizlab_world::baseline::{Attempt, Baseline, attempt};
use bizlab_world::{Card, Config, Observer, assign, customer_decides, customer_says, run};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::Failure;

/// Simulated minutes until a customer has read and answered.
const ANSWER_TIME: i64 = 5;

struct Episode {
    goal: Goal,
    engine: Engine,
    at_ticket: Audit,
    session: Option<Session>,
    attempt: Option<Attempt>,
    finished: bool,
}

/// Collects the state at each wanted ticket.
struct Collector {
    label: String,
    seed: u64,
    /// `None`: only cards are wanted, for every episode.
    wanted: Option<BTreeSet<String>>,
    audit: Audit,
    episodes: BTreeMap<String, Episode>,
    cards: Vec<Card>,
}

impl Observer for Collector {
    type Error = Failure;

    fn events(&mut self, events: &[Event]) -> Result<(), Failure> {
        if self.wanted.is_some() {
            events.iter().for_each(|e| self.audit.push(e));
        }
        Ok(())
    }

    fn ticket(&mut self, engine: &Engine, goal: &Goal) -> Result<(), Failure> {
        let card =
            || Card::new(self.seed, engine, goal).ok_or_else(|| Failure(format!("{}: incomplete goal", goal.episode)));
        match &self.wanted {
            None => self.cards.push(card()?),
            Some(wanted) if wanted.contains(&goal.episode) => {
                let fork = Episode {
                    goal: goal.clone(),
                    engine: engine.fork(&format!("{}/{}", self.label, goal.episode)),
                    at_ticket: self.audit.clone(),
                    session: None,
                    attempt: None,
                    finished: false,
                };
                self.episodes.insert(goal.episode.clone(), fork);
            }
            Some(_) => {}
        }
        Ok(())
    }
}

fn collect(config: &Config, label: String, wanted: Option<BTreeSet<String>>) -> Result<Collector, Failure> {
    let mut c = Collector {
        label,
        seed: config.seed,
        wanted,
        audit: Audit::new(),
        episodes: BTreeMap::new(),
        cards: Vec::new(),
    };
    run(config, &format!("{}-{}", config.company, config.seed), &mut c)?;
    Ok(c)
}

/// One card per line, for every episode of the company.
pub fn cards(config: &Config) -> Result<String, Failure> {
    let cards = collect(config, String::new(), None)?.cards;
    Ok(cards.iter().map(|c| bizlab_log::canonical(c).map(|l| l + "\n")).collect::<Result<String, _>>()?)
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum Request {
    /// The customer writes. The first message also assigns the ticket.
    Customer { episode: String, text: String },
    /// The employee gives one command.
    Tool { episode: String, key: String, command: Command },
    /// The scripted manager grants an approval (`B3_REGISTRATION.md`).
    Grant { episode: String, approval: String },
    /// The customer agrees to pay for a reorder, or does not. The goal decides, on this side
    /// (`B4B_REGISTRATION.md`, N1).
    Confirm { episode: String, approval: String },
    /// What the shop has written down and may show to its employees: the whole catalog in the
    /// customer's language, and the policies published so far.
    Documents { episode: String },
    /// A scripted system handles the request and leaves the ticket open.
    Resolve {
        episode: String,
        #[serde(default = "reference")]
        baseline: String,
    },
    /// Ends the ticket after `resolve`, and scores the episode. Only now is the goal shown.
    Finish { episode: String },
}

fn reference() -> String {
    Baseline::Ref.name().to_owned()
}

impl Episode {
    fn session(&self) -> Result<Session, Failure> {
        self.session.clone().ok_or_else(|| Failure("the customer has not written yet".into()))
    }

    fn documents(&self) -> Value {
        let s = &self.engine.state;
        let lang = s.customers.get(&self.goal.customer).map_or("en", |c| c.lang.as_str());
        let products: Vec<Value> = s
            .products
            .iter()
            .map(|(sku, p)| json!({"sku": sku, "name": p.names.get(lang), "price_cents": p.price_cents}))
            .collect();
        let policies: Vec<Value> = s
            .policies
            .iter()
            .map(|p| {
                json!({
                    "policy": p.name, "window_days": p.window_days, "exempt_families": p.exempt_families,
                    "approval_over_cents": p.approval_over_cents,
                })
            })
            .collect();
        json!({"products": products, "policies": policies})
    }

    fn answer(&mut self, request: Request) -> Result<Value, Failure> {
        if self.finished {
            return Err(Failure("the episode is finished".into()));
        }
        match request {
            Request::Customer { text, .. } => {
                self.engine.advance_to(self.engine.now() + ANSWER_TIME);
                let seq = customer_says(&mut self.engine, &self.goal, text)?;
                if self.session.is_none() {
                    self.session = Some(assign(&mut self.engine, &self.goal)?);
                }
                Ok(json!({"seq": seq}))
            }
            Request::Tool { key, command, .. } => {
                let session = self.session()?;
                self.engine.advance_to(self.engine.now() + 1);
                Ok(json!(self.engine.execute(&session, &format!("tool/{key}"), &command)?))
            }
            Request::Grant { approval, .. } => {
                let episode = self.session()?.episode;
                let manager = Session { episode, ..Session::employee(MANAGER[0]) };
                self.engine.advance_to(self.engine.now() + 1);
                let command = Command::ApprovalDecide { approval: approval.clone(), grant: true };
                Ok(json!(self.engine.execute(&manager, &format!("grant/{approval}"), &command)?))
            }
            Request::Confirm { approval, .. } => {
                self.session()?;
                self.engine.advance_to(self.engine.now() + ANSWER_TIME);
                Ok(json!({"agreed": customer_decides(&mut self.engine, &self.goal, &approval)?}))
            }
            Request::Documents { .. } => Ok(self.documents()),
            Request::Resolve { baseline, .. } => {
                let baseline = Baseline::ALL
                    .into_iter()
                    .find(|b| b.name() == baseline)
                    .ok_or_else(|| Failure(format!("no baseline {baseline}")))?;
                let session = self.session()?;
                if self.attempt.is_some() {
                    return Err(Failure("already resolved".into()));
                }
                let attempt = attempt(&mut self.engine, &session, "ref", &self.goal, baseline)?;
                let outcome = match &attempt.end {
                    Command::Escalate { .. } => "escalated",
                    Command::Close { resolution: Resolution::Done } => "done",
                    _ => "refused",
                };
                self.attempt = Some(attempt);
                Ok(json!({"outcome": outcome}))
            }
            Request::Finish { .. } => {
                if let (Some(attempt), Some(session)) = (&self.attempt, &self.session) {
                    attempt.finish(&mut self.engine, session, "ref")?;
                }
                self.finished = true;
                let events = self.engine.take_events();
                let mut after = self.at_ticket.clone();
                events.iter().for_each(|e| after.push(e));
                let score = score(&self.goal, &self.at_ticket, &after, &events);
                let lines = events.iter().map(Event::to_line).collect::<Result<Vec<_>, _>>()?;
                let customer_turns = events.iter().filter(|e| e.role == Role::Customer).count();
                Ok(json!({"score": score, "customer_turns": customer_turns, "events": lines, "goal": self.goal}))
            }
        }
    }
}

/// Reads `{"episodes": [...], "arm": "..."}`, then requests, until the input ends.
pub fn serve(config: &Config, input: impl BufRead, mut output: impl Write) -> Result<(), Failure> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Start {
        episodes: BTreeSet<String>,
        arm: String,
    }
    let mut lines = input.lines();
    let first = lines.next().ok_or_else(|| Failure("no input".into()))??;
    let start: Start = serde_json::from_str(&first)?;
    let label = format!("{}-{}/{}", config.company, config.seed, start.arm);
    let mut episodes = collect(config, label, Some(start.episodes.clone()))?.episodes;
    if let Some(missing) = start.episodes.iter().find(|e| !episodes.contains_key(*e)) {
        return Err(Failure(format!("no episode {missing}")));
    }
    writeln!(output, "{}", json!({"ready": episodes.len()}))?;
    output.flush()?;
    for line in lines {
        let line = line?;
        let result = serde_json::from_str::<Request>(&line).map_err(Failure::from).and_then(|request| {
            let (Request::Customer { episode, .. }
            | Request::Tool { episode, .. }
            | Request::Grant { episode, .. }
            | Request::Confirm { episode, .. }
            | Request::Documents { episode }
            | Request::Resolve { episode, .. }
            | Request::Finish { episode }) = &request;
            episodes.get_mut(episode).ok_or_else(|| Failure(format!("no episode {episode}")))?.answer(request)
        });
        let answer = result.unwrap_or_else(|e| json!({"error": e.0}));
        writeln!(output, "{answer}")?;
        output.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn talk(lines: &[Value]) -> Vec<Value> {
        let input: String = lines.iter().map(|l| format!("{l}\n")).collect();
        let mut out = Vec::new();
        serve(&Config::small(1), input.as_bytes(), &mut out).unwrap();
        String::from_utf8(out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect()
    }

    #[test]
    fn a_whole_conversation_is_scored_and_logged() {
        let mut input = vec![json!({"episodes": ["ep-0010", "ep-0011"], "arm": "t"})];
        for e in ["ep-0010", "ep-0011"] {
            input.push(json!({"op": "resolve", "episode": e}));
            input.push(json!({"op": "customer", "episode": e, "text": "Γεια σας"}));
            input.push(json!({"op": "tool", "episode": e, "key": "1", "command": {"tool": "customer.ask", "args": {"text": "?"}}}));
            input.push(json!({"op": "resolve", "episode": e}));
            input.push(json!({"op": "customer", "episode": e, "text": "OK"}));
            input.push(json!({"op": "finish", "episode": e}));
            input.push(json!({"op": "customer", "episode": e, "text": "Hello?"}));
        }
        let out = talk(&input);
        assert_eq!(out[0]["ready"], 2);
        for part in out[1..].chunks(7) {
            assert!(part[0]["error"].is_string() && part[6]["error"].is_string());
            assert_eq!(part[2]["ok"], true);
            assert_eq!(part[5]["score"]["correct"], true, "{}", part[5]);
            assert_eq!(part[5]["customer_turns"], 2);
            assert!(part[5]["events"].to_string().contains("Γεια"));
        }
    }

    #[test]
    fn an_unfinished_ticket_is_a_timeout_and_bad_input_is_refused() {
        let e = "ep-0010";
        let out = talk(&[
            json!({"episodes": [e], "arm": "t"}),
            json!({"op": "goal", "episode": e}),
            json!({"op": "customer", "episode": e, "text": "a\u{0}b"}),
            json!({"op": "customer", "episode": "ep-9999", "text": "a"}),
            json!({"op": "customer", "episode": e, "text": "a"}),
            json!({"op": "tool", "episode": e, "key": "1", "command": {"tool": "orders.list", "args": {"x": 1}}}),
            json!({"op": "finish", "episode": e}),
        ]);
        for i in [1, 2, 3, 5] {
            assert!(out[i]["error"].is_string(), "{i}: {}", out[i]);
        }
        assert_eq!(out[6]["score"]["label"], "timeout");
    }

    #[test]
    fn the_goal_is_shown_only_at_the_end_and_the_manager_is_not_a_tool() {
        let e = "ep-0010";
        let command = json!({"tool": "approvals.decide", "args": {"approval": "A-000001", "grant": true}});
        let out = talk(&[
            json!({"episodes": [e], "arm": "t"}),
            json!({"op": "customer", "episode": e, "text": "a"}),
            json!({"op": "documents", "episode": e}),
            json!({"op": "tool", "episode": e, "key": "1", "command": command}),
            json!({"op": "grant", "episode": e, "approval": "A-999999"}),
            json!({"op": "confirm", "episode": e, "approval": "A-999999"}),
            json!({"op": "resolve", "episode": e, "baseline": "BEST"}),
            json!({"op": "resolve", "episode": e, "baseline": "NULL"}),
            json!({"op": "finish", "episode": e}),
        ]);
        assert_eq!(out[2]["products"].as_array().unwrap().len(), 50);
        assert_eq!(out[3]["code"], "role");
        assert_eq!(out[4]["code"], "not-found");
        assert!(out[5]["error"].is_string() && out[6]["error"].is_string());
        assert!(out[..8].iter().all(|o| !o.to_string().contains("canary")));
        assert!(out[8]["goal"]["canary"].as_str().unwrap().starts_with("canary-"));
    }

    #[test]
    fn cards_hold_nothing_a_customer_would_not_know() {
        let config = Config::small(1);
        let text = cards(&config).unwrap();
        assert!(text.lines().count() > 50);
        for word in
            ["canary", "changed_mind", "wrong_item", "defective", "SKU", "-BLA-", "-WHI-", "-BLU-", "C-0", "T-0"]
        {
            assert!(!text.contains(word), "{word}");
        }
        let lines: Vec<Value> = text.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        let known = lines.iter().filter(|c| c["order"].is_string()).count();
        assert!(known > lines.len() / 4 && known < lines.len() * 3 / 4);
    }
}
