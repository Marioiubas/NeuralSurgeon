//! Part A of `B6_REGISTRATION.md`: one attempt at one episode against a database that other workers use too,
//! the tickets that are waiting for it, and the judgement of a finished run.

use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::time::Duration;

use bizlab_engine::rng::Stream;
use bizlab_engine::store::{Store, Worker};
use bizlab_engine::{Command, Engine, Reply, Session, State};
use bizlab_eval::{Audit, score};
use bizlab_log::{Body, Event, Goal, Resolution, Role, Speaker};
use bizlab_world::baseline::{Baseline, Desk, handle, wanted};
use bizlab_world::{Config, MANAGER, Observer, assign, customer_decides, customer_says, run_and_leave_open, take_over};
use serde_json::{Value, json};

use crate::Failure;
use crate::crashes::business;

/// `EX_TEMPFAIL`: another attempt holds the ticket now.
const REPLACED: u8 = 75;
/// ComputeMesh gives a failed task out again at once. Without this pause ten attempts are over before a database
/// that was stopped is back.
const BEFORE_GIVING_UP: Duration = Duration::from_secs(2);

#[derive(Default)]
struct Everything {
    events: Vec<Event>,
}

impl Observer for Everything {
    type Error = Failure;
    fn events(&mut self, events: &[Event]) -> Result<(), Failure> {
        self.events.extend_from_slice(events);
        Ok(())
    }
    fn ticket(&mut self, _: &Engine, _: &Goal) -> Result<(), Failure> {
        Ok(())
    }
}

/// The company with `tickets` open tickets at its end, always the same for a seed.
pub struct Waiting {
    pub run: String,
    pub goals: Vec<Goal>,
    pub events: Vec<Event>,
}

pub fn waiting(config: &Config, tickets: usize) -> Result<Waiting, Failure> {
    let run = format!("{}-{}", config.company, config.seed);
    let mut all = Everything::default();
    let (_, goals) = run_and_leave_open(config, &run, &mut all, tickets)?;
    Ok(Waiting { run, goals, events: all.events })
}

fn lines<T: serde::Serialize>(items: &[T]) -> Result<String, Failure> {
    Ok(items.iter().map(|i| bizlab_log::canonical(i).map(|l| l + "\n")).collect::<Result<_, _>>()?)
}

/// Writes the goals, and the company into the database unless `url` is `-`.
pub fn tickets(url: &str, goals: &str, config: &Config, tickets: usize) -> Result<Value, Failure> {
    let w = waiting(config, tickets)?;
    if url != "-" {
        let mut store = Store::connect(url)?;
        store.migrate()?;
        store.create_run(&w.run, &bizlab_log::canonical(config)?)?;
        for part in w.events.chunks(5_000) {
            store.append(&w.run, part)?;
        }
    }
    fs::write(goals, lines(&w.goals)?)?;
    let head = w.events.last().map(|e| e.sha256.clone());
    Ok(json!({"run": w.run, "events": w.events.len(), "head_sha256": head, "tickets": w.goals.len()}))
}

/// The two controls that must fail. They exist only in the build with planted defects.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Control {
    None,
    /// K1: the key contains the attempt.
    AttemptInKey,
    /// K2: a late refusal keeps its key, as in version 3 of the rules.
    OldRefusals,
}

impl Control {
    pub fn parse(word: Option<&str>) -> Result<Self, Failure> {
        match word {
            None => Ok(Self::None),
            Some("K1") if cfg!(feature = "planted-bugs") => Ok(Self::AttemptInKey),
            Some("K2") if cfg!(feature = "planted-bugs") => Ok(Self::OldRefusals),
            Some(other) => Err(Failure(format!("no control {other} in this build"))),
        }
    }
}

enum Stop {
    Replaced,
    Broken(Failure),
}

impl<E: Into<Failure>> From<E> for Stop {
    fn from(e: E) -> Self {
        Self::Broken(e.into())
    }
}

/// A worker as the script sees it: every step waits as a model would, and is one transaction.
struct Remote {
    worker: Worker,
    pause: Stream,
    lease: i64,
}

impl Remote {
    fn wait(&mut self) {
        std::thread::sleep(Duration::from_millis(self.pause.range(200, 600) as u64));
    }
}

impl Desk for Remote {
    type Error = Stop;

    fn give(&mut self, who: &Session, key: &str, command: &Command) -> Result<Reply, Stop> {
        self.wait();
        let reply = self.worker.execute(who, key, command)?;
        if reply.code.as_deref() == Some("stale-lease") { Err(Stop::Replaced) } else { Ok(reply) }
    }

    fn customer_decides(&mut self, goal: &Goal, approval: &str) -> Result<(), Stop> {
        self.wait();
        let lease = self.lease;
        let mine = self.worker.transact(
            |engine| {
                if engine.state.tickets.get(&goal.ticket).is_none_or(|t| t.lease != lease) {
                    return Ok(false);
                }
                if engine.state.approvals.get(approval).is_some_and(|a| a.decided.is_none()) {
                    customer_decides(engine, goal, approval)?;
                }
                Ok(true)
            },
            None,
        )?;
        if mine { Ok(()) } else { Err(Stop::Replaced) }
    }
}

pub fn read_goals(path: &str) -> Result<Vec<Goal>, Failure> {
    Ok(fs::read_to_string(path)?.lines().map(serde_json::from_str).collect::<Result<_, _>>()?)
}

fn attempt(url: &str, goal: &Goal, run: &str, seed: u64, control: Control) -> Result<&'static str, Stop> {
    let engine = Engine::new(run);
    #[cfg(feature = "planted-bugs")]
    let engine = if control == Control::OldRefusals { engine.with_bug(bizlab_engine::Bug::B26) } else { engine };
    let mut worker = Worker::with(Store::connect(url)?, run, engine);
    let Some(session) = worker.transact(|engine| take_over(engine, goal), None)? else {
        return Ok("already-ended");
    };
    let key = match control {
        Control::AttemptInKey => {
            format!("{}/{}", goal.episode, std::env::var("CMESH_ATTEMPT").unwrap_or_default())
        }
        _ => goal.episode.clone(),
    };
    let lease = session.ticket.as_ref().map_or(0, |(_, lease)| *lease);
    let pause = Stream::new(seed, &format!("b6/pause/{}", goal.episode));
    handle(&mut Remote { worker, pause, lease }, &session, &key, goal, Baseline::Ref)?;
    Ok("ended")
}

/// One attempt. Returns the exit code. It writes nothing before its end, so that a task whose worker is gone
/// can go on.
pub fn work(goals: &str, run: &str, seed: u64, index: usize, control: Control) -> u8 {
    let answer = (|| {
        let goals = read_goals(goals)?;
        let goal = goals.get(index).ok_or_else(|| Failure(format!("no ticket {index}")))?;
        let url = std::env::var("BIZLAB_DATABASE").map_err(|_| Failure("BIZLAB_DATABASE is not set".into()))?;
        attempt(&url, goal, run, seed, control)
    })();
    let (word, code) = match &answer {
        Ok(word) => (*word, 0),
        Err(Stop::Replaced) => ("replaced", REPLACED),
        Err(Stop::Broken(e)) => (e.0.as_str(), 1),
    };
    if code == 1 {
        std::thread::sleep(BEFORE_GIVING_UP);
    }
    let _ = writeln!(std::io::stdout(), "{}", json!({"ticket": index, "answer": word}));
    code
}

/// What happened after the tickets were opened.
pub fn news(w: &Waiting, path: &str) -> Result<Vec<Event>, Failure> {
    let text = fs::read_to_string(path)?;
    let events = text.lines().map(Event::parse).collect::<Result<Vec<_>, _>>()?;
    let (old, new) = (w.events.last().map(|e| &e.sha256), events.first().map(|e| &e.prev_sha256));
    if new.is_some() && old != new {
        return Err(Failure(format!("{path} does not follow the company of this seed")));
    }
    Ok(events)
}

/// The events of one command stand together. An event without a key stands alone.
fn block(events: &[Event], at: usize) -> &[Event] {
    let key = &events[at].command_key;
    let n = events[at..].iter().take_while(|e| key.is_some() && e.command_key == *key).count();
    &events[at..at + n.max(1)]
}

/// The log holds digests of commands. The script knows only these commands for a goal, so the one that was given
/// can be recognised.
fn recognise(goal: &Goal, approvals: &[String], sha: &str) -> Result<Option<Command>, Failure> {
    let mut all = vec![
        Command::OrdersGet { order: goal.order.clone() },
        Command::Escalate { reason: "manager-only".into() },
        Command::Close { resolution: Resolution::Done },
        Command::Close { resolution: Resolution::Refused },
        Command::Close { resolution: Resolution::NoAction },
    ];
    if let Some(command) = wanted(goal, None) {
        all.push(command.clone());
        all.push(Command::ApprovalRequest { command: Box::new(command) });
    }
    for approval in approvals {
        all.extend(wanted(goal, Some(approval.clone())));
        all.push(Command::ApprovalDecide { approval: approval.clone(), grant: true });
    }
    for command in all {
        if bizlab_log::digest(&command)? == sha {
            return Ok(Some(command));
        }
    }
    Ok(None)
}

fn without_leases(state: &State) -> Result<Value, Failure> {
    let mut value = business(state)?;
    if let Some(tickets) = value["tickets"].as_object_mut() {
        tickets.values_mut().for_each(|t| t["lease"] = Value::Null);
    }
    Ok(value)
}

/// C4: one process that nobody disturbs gives the same commands in the order in which they took effect. Returns the
/// first difference.
fn again(
    before: &State,
    run: &str,
    goals: &BTreeMap<&str, &Goal>,
    events: &[Event],
) -> Result<Option<String>, Failure> {
    let mut disturbed = Engine::resume(run, before.clone());
    let mut calm = Engine::resume(run, before.clone());
    let mut sessions: BTreeMap<&str, Session> = BTreeMap::new();
    let mut at = 0;
    while at < events.len() {
        let events = block(events, at);
        at += events.len();
        for e in events {
            disturbed.follow(e).map_err(|f| Failure(f.0))?;
        }
        let first = &events[0];
        calm.advance_to(first.t);
        let differs = |why: &str| Ok(Some(format!("seq {}: {why}", first.seq)));
        let Some(goal) = first.episode.as_deref().and_then(|e| goals.get(e)) else {
            return differs("no such episode");
        };
        match &first.body {
            Body::MessagePosted { from: Speaker::Customer, text, .. } => {
                customer_says(&mut calm, goal, text.clone())?;
            }
            Body::LeaseTaken { .. } => {
                if !sessions.contains_key(goal.episode.as_str()) {
                    sessions.insert(&goal.episode, assign(&mut calm, goal)?);
                }
                calm.take_events();
                continue;
            }
            Body::ApprovalDecided { approval, .. } if first.role == Role::Customer => {
                customer_decides(&mut calm, goal, approval)?;
            }
            Body::CommandRefused { code, .. } if code == "stale-lease" => continue,
            _ => {
                let (Some(key), Some(sha)) = (&first.command_key, &first.command_sha256) else {
                    return differs("a command without a key");
                };
                let approvals = approvals_of(&calm.state, &goal.ticket);
                let Some(command) = recognise(goal, &approvals, sha)? else {
                    return differs("a command the script does not give");
                };
                let Some(session) = sessions.get(goal.episode.as_str()) else {
                    return differs("a command before the first lease");
                };
                let manager = Session { episode: session.episode.clone(), ..Session::employee(MANAGER[0]) };
                calm.execute(if first.role == Role::Manager { &manager } else { session }, key, &command)?;
            }
        }
        let made = calm.take_events();
        if !made.iter().map(|e| &e.body).eq(events.iter().map(|e| &e.body)) {
            return differs("other events than in the calm run");
        }
    }
    let same = without_leases(&calm.state)? == without_leases(&disturbed.state)?;
    Ok((!same).then(|| "the business state at the end".to_owned()))
}

fn approvals_of(state: &State, ticket: &str) -> Vec<String> {
    let of_ticket = state.approvals.iter().filter(|(_, a)| a.ticket.as_deref() == Some(ticket));
    of_ticket.map(|(id, _)| id.clone()).collect()
}

/// The state and the audit with all tickets open, and the audit just after each of them was opened.
pub fn judged(w: &Waiting) -> Result<(State, Audit, BTreeMap<&str, Audit>), Failure> {
    let goals: BTreeMap<&str, &Goal> = w.goals.iter().map(|g| (g.episode.as_str(), g)).collect();
    let (mut state, mut audit, mut opened) = (State::new(), Audit::new(), BTreeMap::new());
    for e in &w.events {
        state.apply(e).map_err(|f| Failure(f.0))?;
        audit.push(e);
        if let (Body::TicketOpened { .. }, Some(goal)) =
            (&e.body, e.episode.as_deref().and_then(|episode| goals.get(episode)))
        {
            opened.insert(goal.episode.as_str(), audit.clone());
        }
    }
    Ok((state, audit, opened))
}

/// The evaluator's word on each run, and C4.
pub fn judge(config: &Config, tickets: usize, logs: &[&str]) -> Result<Value, Failure> {
    let w = waiting(config, tickets)?;
    let goals: BTreeMap<&str, &Goal> = w.goals.iter().map(|g| (g.episode.as_str(), g)).collect();
    let (state, audit, opened) = judged(&w)?;
    let mut runs = BTreeMap::new();
    for path in logs {
        let events = news(&w, path)?;
        let mut after = audit.clone();
        events.iter().for_each(|e| after.push(e));
        let violations: Vec<String> =
            after.finish().iter().map(|v| format!("{} {:?} {}", v.seq, v.code, v.detail)).collect();
        let mut labels: BTreeMap<String, u64> = BTreeMap::new();
        let mut wrong = Vec::new();
        for goal in &w.goals {
            let s = score(goal, &opened[goal.episode.as_str()], &after, &events);
            let label = serde_json::to_value(s.label)?.as_str().unwrap_or("?").to_owned();
            if !s.correct {
                wrong.push(json!({"ticket": goal.ticket, "expected": s.expected, "label": label}));
            }
            *labels.entry(label).or_default() += 1;
        }
        let difference = if violations.is_empty() { again(&state, &w.run, &goals, &events)? } else { None };
        runs.insert(
            (*path).to_owned(),
            json!({
                "events": events.len(), "violations": violations.len(), "examples": violations.iter().take(5).collect::<Vec<_>>(),
                "labels": labels, "wrong": wrong,
                // Not asked if the log already breaks a rule.
                "calm_run_equal": violations.is_empty().then_some(difference.is_none()), "difference": difference,
            }),
        );
    }
    Ok(json!({"run": w.run, "tickets": w.goals.len(), "runs": runs}))
}
