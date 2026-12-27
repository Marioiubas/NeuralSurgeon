//! `B6B_REGISTRATION.md`: the desk of a worker that is a language model, on a database that other workers use too.
//!
//! Every request says which episode it is about and under which lease. This program remembers nothing about an attempt,
//! so an attempt that is gone leaves nothing behind but the log and the notebook.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use bizlab_engine::notebook::{self, Entry};
use bizlab_engine::store::{Store, StoreError, Worker};
use bizlab_engine::{Command, Engine, Session};
use bizlab_eval::{Audit, score};
use bizlab_log::{Body, Goal};
use bizlab_world::{Card, Config, MANAGER, assign, customer_decides, customer_says, session};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::Failure;
use crate::cluster::{judged, news, read_goals, waiting};

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum Request {
    /// A new attempt takes the ticket. `text` is the customer's first message, written only if there is none.
    Open { url: String, episode: String, text: String },
    /// One command, and in the same transaction what the customer or the manager says to it. `answers` is what the
    /// customer says to the first question and to every later one. With `pause`, the test of `B6C_REGISTRATION.md`
    /// stops here if the command has an effect and only its commit is missing.
    Tool {
        url: String,
        episode: String,
        lease: i64,
        key: String,
        command: Command,
        answers: [String; 2],
        pause: Option<PathBuf>,
    },
    /// An entry of the notebook.
    Note { url: String, lease: i64, entry: Entry },
}

struct Desks {
    run: String,
    goals: BTreeMap<String, Goal>,
    /// The engine when the last ticket had been opened, before any work on one: the same in all databases. It spares
    /// them the reading; each is checked against it, and whatever came later is read by the worker.
    start: Option<Engine>,
    workers: BTreeMap<String, Worker>,
    /// Planted fault K4: entries are written without looking at the lease.
    always: bool,
    /// Planted fault K5: a connection without limits.
    endless: bool,
}

#[cfg(feature = "planted-bugs")]
fn connect(url: &str, endless: bool) -> Result<Store, StoreError> {
    if endless { Store::connect_without_limits(url) } else { Store::connect(url) }
}

#[cfg(not(feature = "planted-bugs"))]
fn connect(url: &str, _: bool) -> Result<Store, StoreError> {
    Store::connect(url)
}

/// Writes `<place>.at` and waits for `<place>.go`.
fn wait_at(place: &Path) {
    if std::fs::write(place.with_extension("at"), "").is_ok() {
        while !place.with_extension("go").exists() {
            std::thread::sleep(Duration::from_millis(10));
        }
    }
}

impl Desks {
    fn worker(&mut self, url: &str) -> Result<&mut Worker, Failure> {
        if !self.workers.contains_key(url) {
            let mut store = connect(url, self.endless)?;
            if self.start.is_none() {
                let events = store.events(&self.run, 0)?;
                let opened =
                    events.iter().rposition(|e| matches!(e.body, Body::TicketOpened { .. })).map_or(0, |n| n + 1);
                let mut engine = Engine::new(&self.run);
                for e in &events[..opened] {
                    engine.follow(e).map_err(|f| Failure(f.0))?;
                }
                self.start = Some(engine);
            }
            let start = self.start.as_ref().ok_or_else(|| Failure("no company".into()))?;
            if store.sha256_at(&self.run, start.state.seq)?.as_ref() != Some(&start.state.head) {
                return Err(Failure(format!("{url} holds another company")));
            }
            self.workers.insert(url.to_owned(), Worker::with(store, &self.run, start.fork(&self.run)));
        }
        self.workers.get_mut(url).ok_or_else(|| Failure("no worker".into()))
    }

    fn goal(&self, episode: &str) -> Result<Goal, Failure> {
        self.goals.get(episode).cloned().ok_or_else(|| Failure(format!("no episode {episode}")))
    }

    fn answer(&mut self, request: Request) -> Result<Value, Failure> {
        let (run, always) = (self.run.clone(), self.always);
        match request {
            Request::Open { url, episode, text } => {
                let goal = self.goal(&episode)?;
                Ok(self.worker(&url)?.locked(
                    |engine, tx| {
                        let ticket = engine.state.tickets.get(&goal.ticket);
                        if ticket.is_some_and(|t| !t.open) {
                            return Ok(json!({"ended": true}));
                        }
                        if ticket.is_some_and(|t| t.lease == 0) {
                            customer_says(engine, &goal, text)?;
                        }
                        let lease = assign(engine, &goal)?.ticket.map_or(0, |(_, lease)| lease);
                        let entries = notebook::read(tx, &run, &goal.episode)?;
                        Ok(json!({"ended": false, "lease": lease, "entries": entries}))
                    },
                    None,
                )?)
            }
            Request::Tool { url, episode, lease, key, command, answers, pause } => {
                let goal = self.goal(&episode)?;
                if let Err(e) = bizlab_log::digest(&command) {
                    return Ok(json!({"error": e.to_string()})); // a text that no event can hold
                }
                let who = session(&goal, lease);
                let effect = matches!(
                    command,
                    Command::ReturnOpen { .. } | Command::ExchangeOpen { .. } | Command::Reorder { .. }
                );
                Ok(self.worker(&url)?.locked_until(
                    |engine, tx| {
                        let repeated = engine.state.answers.contains_key(&key);
                        let reply = engine.execute(&who, &key, &command)?;
                        let mut answer = json!(reply);
                        if !reply.ok {
                            return Ok(answer);
                        }
                        match &command {
                            Command::Ask { .. } if repeated => {
                                answer["heard"] = json!(notebook::said_to(tx, &run, &key)?);
                            }
                            Command::Ask { .. } => {
                                let before = notebook::answered(tx, &run, &goal.ticket)?;
                                let [first, later] = answers;
                                let text = if before == 0 { first } else { later };
                                customer_says(engine, &goal, text.clone())?;
                                answer["heard"] = json!(text);
                            }
                            Command::ApprovalRequest { command } => {
                                let approval = reply.data["approval"].as_str().unwrap_or_default();
                                let decided = |e: &Engine| e.state.approvals.get(approval).and_then(|a| a.decided);
                                if decided(engine).is_none() {
                                    if matches!(**command, Command::Reorder { .. }) {
                                        customer_decides(engine, &goal, approval)?;
                                    } else {
                                        let manager =
                                            Session { episode: who.episode.clone(), ..Session::employee(MANAGER[0]) };
                                        let grant =
                                            Command::ApprovalDecide { approval: approval.to_owned(), grant: true };
                                        engine.execute(&manager, &format!("grant/{approval}"), &grant)?;
                                    }
                                }
                                answer["granted"] = json!(decided(engine).is_some_and(|(granted, _)| granted));
                            }
                            _ => {}
                        }
                        Ok(answer)
                    },
                    |answer| {
                        if let Some(place) = pause.filter(|_| effect && answer["ok"] == true) {
                            wait_at(&place);
                        }
                    },
                    None,
                )?)
            }
            Request::Note { url, lease, entry } => {
                let goal = self.goal(&entry.episode)?;
                let written = self.worker(&url)?.locked(
                    |engine, tx| notebook::write(engine, tx, &run, (&goal.ticket, lease), &entry, always),
                    None,
                )?;
                Ok(json!({"written": written}))
            }
        }
    }
}

/// Answers requests, one JSON object per line. A line that is no request, such as a tool that does not exist, gets an
/// error as its answer; an error of the database ends the program.
pub fn serve(
    run: &str,
    goals: &str,
    control: &[&str],
    input: impl BufRead,
    mut out: impl Write,
) -> Result<(), Failure> {
    let (always, endless) = match control {
        [] => (false, false),
        ["K4"] if cfg!(feature = "planted-bugs") => (true, false),
        ["K5"] if cfg!(feature = "planted-bugs") => (false, true),
        _ => return Err(Failure(format!("no control {control:?} in this build"))),
    };
    let goals = read_goals(goals)?.into_iter().map(|g| (g.episode.clone(), g)).collect();
    let mut desks = Desks { run: run.to_owned(), goals, start: None, workers: BTreeMap::new(), always, endless };
    for line in input.lines() {
        let answer = match serde_json::from_str::<Request>(&line?) {
            Ok(request) => desks.answer(request)?,
            Err(e) => json!({"error": e.to_string()}),
        };
        writeln!(out, "{answer}")?;
        out.flush()?;
    }
    Ok(())
}

/// What the customers of the open tickets know, one card per line.
pub fn cards(config: &Config, tickets: usize) -> Result<String, Failure> {
    let w = waiting(config, tickets)?;
    let mut engine = Engine::new(&w.run);
    for e in &w.events {
        engine.follow(e).map_err(|f| Failure(f.0))?;
    }
    let mut out = String::new();
    for goal in &w.goals {
        let card = Card::new(config.seed, &engine, goal);
        let card = card.ok_or_else(|| Failure(format!("{}: incomplete goal", goal.episode)))?;
        out += &(bizlab_log::canonical(&card)? + "\n");
    }
    Ok(out)
}

/// The evaluator's word on every ticket that each log speaks of.
pub fn marks(config: &Config, tickets: usize, logs: &[&str]) -> Result<Value, Failure> {
    let w = waiting(config, tickets)?;
    let (_, audit, opened) = judged(&w)?;
    let mut runs = BTreeMap::new();
    for path in logs {
        let events = news(&w, path)?;
        let mut after: Audit = audit.clone();
        events.iter().for_each(|e| after.push(e));
        let found: Vec<String> =
            after.finish().iter().map(|v| format!("{} {:?} {}", v.seq, v.code, v.detail)).collect();
        let named: BTreeSet<&str> = events.iter().filter_map(|e| e.episode.as_deref()).collect();
        let of = |goal: &Goal| {
            let s = score(goal, &opened[goal.episode.as_str()], &after, &events);
            json!({"correct": s.correct, "expected": s.expected, "label": s.label})
        };
        let tickets: BTreeMap<&str, Value> = w
            .goals
            .iter()
            .filter(|g| named.contains(g.episode.as_str()))
            .map(|g| (g.episode.as_str(), of(g)))
            .collect();
        runs.insert((*path).to_owned(), json!({"violations": found, "tickets": tickets}));
    }
    Ok(json!({"run": w.run, "runs": runs}))
}
