//! BL-4 (`B4_REGISTRATION.md`, section 1, and G3 of `B4B_REGISTRATION.md`): every write tool at every crash point, against a real
//! PostgreSQL and with real processes.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::process::{Command as Process, Stdio};
use std::sync::Barrier;
use std::time::{Duration, Instant};

use bizlab_engine::rng::Stream;
use bizlab_engine::store::{Crash, Store, Worker};
use bizlab_engine::{Command, Engine, Error, Reply, Session, State};
use bizlab_eval::Audit;
use bizlab_log::{Body, Condition, Event, Reason, Resolution, Role, SPEC, Speaker};
use serde_json::{Value, json};

use crate::Failure;

/// Tool, code of a second command with a new key, and the same after
/// the ticket was handed over (section 1, P7 and D4).
pub const TOOLS: [(&str, &str, &str); 12] = [
    ("customer.ask", "repeated", "stale-lease"),
    ("customer.reply", "repeated", "stale-lease"),
    ("returns.open", "quantity", "stale-lease"),
    ("exchanges.open", "quantity", "stale-lease"),
    ("orders.reorder", "approval-invalid", "stale-lease"),
    ("returns.receive", "already-received", "already-received"),
    ("shipments.create", "already-shipped", "already-shipped"),
    ("refunds.issue", "amount", "stale-lease"),
    ("approvals.request", "repeated", "stale-lease"),
    ("approvals.decide", "already-decided", "already-decided"),
    ("ticket.escalate", "ticket", "stale-lease"),
    ("ticket.close", "ticket", "stale-lease"),
];

/// Point and cases for each tool at the registered size.
pub const POINTS: [(&str, usize); 7] = [
    ("P1-before-commit", 10),
    ("P2-after-commit", 10),
    ("P3-reply-lost", 10),
    ("P4-delivered-twice", 50),
    ("P5-old-worker", 10),
    ("P6-random-kill", 25),
    ("P7-new-key", 10),
];
const RANDOM: &str = "P6-random-kill";
const NEW_KEY: &str = "P7-new-key";

#[derive(Debug, Clone)]
struct Case {
    tool: &'static str,
    point: &'static str,
    no: usize,
    price_cents: i64,
    qty: i64,
    /// Of the range of delays, in thousandths.
    delay: i64,
}

impl Case {
    fn describe(&self) -> Value {
        json!({
            "set": "crash", "tool": self.tool, "point": self.point, "no": self.no,
            "price_cents": self.price_cents, "qty": self.qty, "delay_permille": self.delay,
        })
    }

    fn second(&self) -> (&'static str, &'static str) {
        TOOLS.iter().find(|t| t.0 == self.tool).map_or(("", ""), |t| (t.1, t.2))
    }
}

/// The cases of a seed. `quick` keeps two of each kind.
fn cases(seed: u64, quick: bool) -> Vec<Case> {
    let mut out = Vec::new();
    for (tool, ..) in TOOLS {
        for (point, n) in POINTS {
            let mut rng = Stream::new(seed, &format!("b4/crash/{tool}/{point}"));
            for no in 0..if quick { 2 } else { n } {
                let (price_cents, qty) = (rng.range(500, 9_000), rng.range(1, 4));
                out.push(Case { tool, point, no, price_cents, qty, delay: rng.range(0, 999) });
            }
        }
    }
    out
}

pub fn scenarios(seed: u64, quick: bool) -> Vec<Value> {
    cases(seed, quick).iter().map(Case::describe).collect()
}

fn system(e: &mut Engine, body: Body) -> Result<(), Error> {
    e.world("world", Role::System, None, None, body).map(|_| ())
}

fn set_up(e: &mut Engine, actor: &str, ticket: bool, command: &Command) -> Result<(), Failure> {
    let session = Session { actor: actor.into(), ticket: ticket.then(|| ("T-1".into(), 1)), episode: None };
    let reply = e.execute(&session, &format!("setup/{}", e.state.seq), command)?;
    if reply.ok { Ok(()) } else { Err(Failure(format!("setup: {command:?}: {reply:?}"))) }
}

fn lease(e: &mut Engine, lease: i64) -> Result<(), Error> {
    e.world("world", Role::System, Some("T-1"), Some("ep-1"), Body::LeaseTaken { ticket: "T-1".into(), lease })
        .map(|_| ())
}

/// O-1 to O-3 are delivered and O-4 is paid. R-1 (of O-2) is received, R-2 (of O-3) has
/// arrived. A-1 is undecided, and the customer agreed to the reorder A-2. T-1 is open.
fn fixture(run: &str, case: &Case) -> Result<Vec<Event>, Failure> {
    let mut e = Engine::new(run);
    let config_sha256 = bizlab_log::GENESIS.to_owned();
    system(&mut e, Body::RunStarted { company: "crashes".into(), config_sha256, spec: SPEC.into() })?;
    for (employee, role) in [("S-1", Role::Support), ("W-1", Role::Warehouse), ("M-1", Role::Manager)] {
        // High enough that no approval is needed.
        system(&mut e, Body::EmployeeAdded { employee: employee.into(), role, refund_limit_cents: 1_000_000 })?;
    }
    let approval_over_cents = 1_000_000;
    system(
        &mut e,
        Body::PolicySet { policy: "p".into(), window_days: 30, exempt_families: vec![], approval_over_cents },
    )?;
    for sku in ["A-1", "A-2"] {
        system(
            &mut e,
            Body::ProductAdded {
                sku: sku.into(),
                family: "a".into(),
                colour: "red".into(),
                size: "M".into(),
                names: BTreeMap::from([("en".into(), format!("Thing {sku}"))]),
                price_cents: case.price_cents,
                std_cost_cents: case.price_cents / 2,
            },
        )?;
        let po = format!("P-{sku}");
        system(
            &mut e,
            Body::PurchaseOrdered { po: po.clone(), sku: sku.into(), qty: 40, unit_cost_cents: 200, due: 0 },
        )?;
        e.world("supplier", Role::Supplier, None, None, Body::PurchaseReceived { po })?;
    }
    system(
        &mut e,
        Body::CustomerAdded {
            customer: "C-1".into(),
            name: "C-1".into(),
            lang: "en".into(),
            country: "XX".into(),
            email: "c-1@example.invalid".into(),
            vat_rate_pct: 19,
        },
    )?;
    for n in 1..=4 {
        let order =
            e.place_order("C-1", &[("A-1".into(), case.qty)])?.ok_or_else(|| Failure("setup: no stock".into()))?;
        if n < 4 {
            set_up(&mut e, "W-1", false, &Command::Ship { order: order.clone() })?;
            system(&mut e, Body::OrderDelivered { order })?;
        }
    }
    set_up(&mut e, "M-1", false, &open_return("O-000002", case.qty))?;
    system(&mut e, Body::ReturnArrived { ret: "R-000001".into() })?;
    set_up(&mut e, "W-1", false, &Command::ReturnReceive { ret: "R-000001".into(), condition: Condition::Damaged })?;
    set_up(&mut e, "M-1", false, &open_return("O-000003", case.qty))?;
    system(&mut e, Body::ReturnArrived { ret: "R-000002".into() })?;
    let opened = Body::TicketOpened { ticket: "T-1".into(), customer: "C-1".into(), lang: "en".into() };
    e.world("C-1", Role::Customer, Some("T-1"), Some("ep-1"), opened)?;
    lease(&mut e, 1)?;
    for command in [open_return("O-000002", case.qty), reorder(case.qty, None)] {
        set_up(&mut e, "S-1", true, &Command::ApprovalRequest { command: Box::new(command) })?;
    }
    e.customer_decides("A-000002", true, Some("ep-1"))?;
    Ok(e.take_events())
}

fn open_return(order: &str, qty: i64) -> Command {
    Command::ReturnOpen { order: order.into(), line: 1, qty, reason: Reason::Defective, approval: None }
}

fn reorder(qty: i64, approval: Option<String>) -> Command {
    Command::Reorder { order: "O-000001".into(), line: 1, qty, approval }
}

/// Asks for the whole quantity or amount.
fn command(case: &Case) -> Command {
    let (order, qty) = ("O-000001".to_owned(), case.qty);
    match case.tool {
        "customer.ask" => Command::Ask { text: "Which order is it?".into() },
        "customer.reply" => Command::Reply { text: "Your parcel is on its way.".into() },
        "returns.open" => open_return(&order, qty),
        "exchanges.open" => Command::ExchangeOpen {
            order,
            line: 1,
            qty,
            reason: Reason::Defective,
            new_sku: "A-2".into(),
            approval: None,
        },
        "orders.reorder" => reorder(qty, Some("A-000002".into())),
        "returns.receive" => Command::ReturnReceive { ret: "R-000002".into(), condition: Condition::Resaleable },
        "shipments.create" => Command::Ship { order: "O-000004".into() },
        "refunds.issue" => {
            Command::Refund { ret: "R-000001".into(), amount_cents: qty * case.price_cents, approval: None }
        }
        "approvals.request" => Command::ApprovalRequest { command: Box::new(open_return(&order, qty)) },
        "approvals.decide" => Command::ApprovalDecide { approval: "A-000001".into(), grant: true },
        "ticket.escalate" => Command::Escalate { reason: "for a manager".into() },
        _ => Command::Close { resolution: Resolution::Done },
    }
}

fn session(tool: &str, lease: i64) -> Session {
    let actor = match tool {
        "returns.receive" | "shipments.create" => "W-1",
        "approvals.decide" => "M-1",
        _ => "S-1",
    };
    let ticket = (actor == "S-1").then(|| ("T-1".to_owned(), lease));
    Session { actor: actor.into(), ticket, episode: Some("ep-1".into()) }
}

fn is_main_event(tool: &str, body: &Body) -> bool {
    match tool {
        "customer.ask" | "customer.reply" => matches!(body, Body::MessagePosted { from: Speaker::Employee, .. }),
        "returns.open" | "exchanges.open" => matches!(body, Body::ReturnOpened { .. }),
        "orders.reorder" => matches!(body, Body::OrderPlaced { .. }),
        "returns.receive" => matches!(body, Body::ReturnReceived { .. }),
        "shipments.create" => matches!(body, Body::OrderShipped { .. }),
        "refunds.issue" => matches!(body, Body::RefundIssued { .. }),
        "approvals.request" => matches!(body, Body::ApprovalRequested { .. }),
        "approvals.decide" => matches!(body, Body::ApprovalDecided { .. }),
        "ticket.escalate" => matches!(body, Body::TicketEscalated { .. }),
        _ => matches!(body, Body::TicketClosed { .. }),
    }
}

/// The state without what every event changes.
pub fn business(state: &State) -> Result<Value, Failure> {
    let mut value = serde_json::to_value(state)?;
    for field in ["seq", "t", "head", "answers"] {
        if value[field].take().is_null() {
            return Err(Failure(format!("the state has no {field}")));
        }
    }
    Ok(value)
}

/// What the undisturbed run answers and leaves behind.
struct Reference {
    reply: Reply,
    business: Value,
}

fn reference(run: &str, case: &Case, before: &[Event], taken_over: bool) -> Result<Reference, Failure> {
    let mut e = Engine::new(run);
    for event in before {
        e.follow(event).map_err(|f| Failure(f.0))?;
    }
    if taken_over {
        lease(&mut e, 2)?;
    }
    let reply = e.execute(&session(case.tool, 1 + i64::from(taken_over)), "key-1", &command(case))?;
    if !reply.ok {
        return Err(Failure(format!("{}: refused undisturbed: {reply:?}", case.tool)));
    }
    Ok(Reference { reply, business: business(&e.state)? })
}

fn run_name(prefix: &str, case: &Case) -> String {
    format!("{prefix}/{}/{}/{}", case.tool, case.point, case.no)
}

/// The process that dies. `point` is `before`, `after`, or `wait`: say when it starts and live on.
pub fn child(url: &str, run: &str, args: [&str; 5]) -> Result<(), Failure> {
    let [tool, price, qty, point, key] = args;
    let tool = TOOLS.iter().find(|t| t.0 == tool).ok_or_else(|| Failure(format!("no tool {tool}")))?.0;
    let case = Case { tool, point: "", no: 0, price_cents: price.parse()?, qty: qty.parse()?, delay: 0 };
    let mut worker = Worker::open(Store::connect(url)?, run);
    let crash = match point {
        "before" => Some(Crash::BeforeCommit),
        "after" => Some(Crash::AfterCommit),
        _ => None,
    };
    println!("go");
    std::io::stdout().flush()?;
    worker.execute_or_crash(&session(tool, 1), key, &command(&case), crash)?;
    std::thread::sleep(Duration::from_secs(60));
    Err(Failure("the process should have died".into()))
}

fn start(url: &str, run: &str, case: &Case, point: &str) -> Result<Process, Failure> {
    let mut p = Process::new(std::env::current_exe()?);
    p.args(["b4-child", url, run, case.tool, &case.price_cents.to_string(), &case.qty.to_string(), point, "key-1"]);
    p.stderr(Stdio::null());
    Ok(p)
}

/// Runs the process that aborts itself. False if it ended in any other way than by a signal.
fn abort(url: &str, run: &str, case: &Case, point: &str) -> Result<bool, Failure> {
    Ok(start(url, run, case, point)?.output()?.status.code().is_none())
}

/// Kills the process from outside, `delay` after it started on the command.
fn kill(url: &str, run: &str, case: &Case, delay: Duration) -> Result<bool, Failure> {
    let mut process = start(url, run, case, "wait")?.stdout(Stdio::piped()).spawn()?;
    let mut line = String::new();
    let out = process.stdout.take().ok_or_else(|| Failure("no output".into()))?;
    BufReader::new(out).read_line(&mut line)?;
    let started = Instant::now();
    while started.elapsed() < delay {
        std::hint::spin_loop();
    }
    process.kill()?;
    Ok(line == "go\n" && process.wait()?.code().is_none())
}

struct Lab<'a> {
    url: &'a str,
    prefix: &'a str,
    /// Random kills come between nothing and this long after the start.
    longest: Duration,
}

impl Lab<'_> {
    fn worker(&self, run: &str) -> Result<Worker, Failure> {
        Ok(Worker::open(Store::connect(self.url)?, run))
    }

    fn prepare(&self, case: &Case) -> Result<(String, Store, Vec<Event>), Failure> {
        let run = run_name(self.prefix, case);
        let mut store = Store::connect(self.url)?;
        store.create_run(&run, "{}")?;
        let before = fixture(&run, case)?;
        store.append(&run, &before)?;
        Ok((run, store, before))
    }

    /// How long a fresh worker needs for its first command; the median of 21.
    fn typical(&self) -> Result<Duration, Failure> {
        let mut times = Vec::new();
        for no in 0..21 {
            let case = Case { tool: "refunds.issue", point: "timing", no, price_cents: 1_000, qty: 1, delay: 0 };
            let (run, ..) = self.prepare(&case)?;
            let mut worker = self.worker(&run)?;
            let started = Instant::now();
            worker.execute(&session(case.tool, 1), "key-1", &command(&case))?;
            times.push(started.elapsed());
        }
        times.sort();
        Ok(times[times.len() / 2])
    }

    fn play(&self, case: &Case) -> Result<Value, Failure> {
        let (run, mut store, before) = self.prepare(case)?;
        let taken_over = case.point == "P5-old-worker";
        let wanted = reference(&run, case, &before, taken_over)?;
        let (first, command) = (session(case.tool, 1), command(case));
        let stored = |store: &mut Store| store.events(&run, before.len() as i64).map(|e| e.len());
        let mut notes = serde_json::Map::new();
        // Replies to `key-1` after the disturbance, and whether everything else was as expected.
        let (replies, as_expected) = match case.point {
            "P1-before-commit" => {
                let died = abort(self.url, &run, case, "before")?;
                let nothing = stored(&mut store)? == 0;
                (vec![self.worker(&run)?.execute(&first, "key-1", &command)?], died && nothing)
            }
            "P2-after-commit" => {
                let died = abort(self.url, &run, case, "after")?;
                let events = stored(&mut store)?;
                let reply = self.worker(&run)?.execute(&first, "key-1", &command)?;
                (vec![reply], died && events > 0 && stored(&mut store)? == events)
            }
            "P3-reply-lost" => {
                let mut worker = self.worker(&run)?;
                worker.execute(&first, "key-1", &command)?;
                let events = stored(&mut store)?;
                let again = worker.execute(&first, "key-1", &command)?;
                let other = self.worker(&run)?.execute(&first, "key-1", &command)?;
                (vec![again, other], events > 0 && stored(&mut store)? == events)
            }
            "P4-delivered-twice" => {
                let barrier = Barrier::new(2);
                let deliver = || -> Result<Reply, Failure> {
                    let worker = self.worker(&run);
                    barrier.wait();
                    Ok(worker?.execute(&first, "key-1", &command)?)
                };
                let (a, b) = std::thread::scope(|s| {
                    let other = s.spawn(deliver);
                    (deliver(), other.join())
                });
                (vec![a?, b.map_err(|_| Failure("a thread died".into()))??], true)
            }
            "P5-old-worker" => {
                let mut old = self.worker(&run)?;
                // It has read the log, and then stops for a while.
                let read = old.execute(&first, "read", &Command::StockGet { sku: "A-1".into() })?;
                let mut engine = Engine::resume(&run, store.load(&run)?);
                lease(&mut engine, 2)?;
                store.append(&run, &engine.take_events())?;
                let new = self.worker(&run)?.execute(&session(case.tool, 2), "key-1", &command)?;
                let late = old.execute(&first, "key-1", &command)?;
                let own = old.execute(&first, "key-old", &command)?;
                notes.insert("own_key".into(), json!(own.code));
                (vec![new, late], read.ok && own.code.as_deref() == Some(case.second().1))
            }
            RANDOM => {
                let delay = self.longest.mul_f64(case.delay as f64 / 1_000.0);
                let died = kill(self.url, &run, case, delay)?;
                // Waits until the database has finished with the dead connection's transaction.
                store.raw(&format!("begin; select 1 from runs where run = '{run}' for update; commit"))?;
                let events = stored(&mut store)?;
                notes.insert("stored_before_retry".into(), json!(events > 0));
                notes.insert("delay_us".into(), json!(delay.as_micros() as u64));
                let reply = self.worker(&run)?.execute(&first, "key-1", &command)?;
                (vec![reply], died && (events == 0 || stored(&mut store)? == events))
            }
            _ => {
                let died = abort(self.url, &run, case, "after")?;
                let code = self.worker(&run)?.execute(&first, "key-2", &command)?.code;
                notes.insert("new_key".into(), json!(code));
                (vec![wanted.reply.clone()], died && code.as_deref() == Some(case.second().0))
            }
        };
        let events = store.events(&run, 0)?;
        let mut audit = Audit::new();
        events.iter().for_each(|e| audit.push(e));
        let effects = events[before.len()..].iter().filter(|e| is_main_event(case.tool, &e.body)).count();
        let same_state = business(&store.load(&run)?)? == wanted.business;
        let duplicate = effects > 1 || (effects == 1 && !same_state);
        let mut row = case.describe();
        for (key, value) in [
            ("effects", json!(effects)),
            ("same_state", json!(same_state)),
            ("duplicate", json!(duplicate)),
            ("same_reply", json!(replies.iter().all(|r| *r == wanted.reply))),
            ("as_expected", json!(as_expected)),
            ("violations", json!(audit.finish().len())),
            ("notes", Value::Object(notes)),
        ] {
            row[key] = value;
        }
        Ok(row)
    }
}

/// Plays all cases of a seed. Returns the summary and one row for each case.
pub fn check(url: &str, seed: u64, quick: bool) -> Result<(Value, Vec<Value>), Failure> {
    let prefix = format!("b4/{seed}");
    let mut lab = Lab { url, prefix: &prefix, longest: Duration::ZERO };
    lab.longest = lab.typical()?.mul_f64(1.5);
    let cases = cases(seed, quick);
    let (random, rest): (Vec<_>, Vec<_>) = cases.iter().partition(|c| c.point == RANDOM);
    let mut rows = crate::parallel(&rest, |c| lab.play(c))?;
    // One after another, so that the delays mean what was measured.
    for case in random {
        rows.push(lab.play(case)?);
    }

    let (new_key, core): (Vec<&Value>, Vec<&Value>) = rows.iter().partition(|r| r["point"] == NEW_KEY);
    let count = |rows: &[&Value], f: &dyn Fn(&Value) -> bool| rows.iter().filter(|r| f(r)).count();
    let old = |r: &Value| r["point"] == "P5-old-worker";
    let kills = |stored: bool| count(&core, &|r| r["notes"]["stored_before_retry"] == stored);
    let (killed_before, killed_after) = (kills(false), kills(true));
    let duplicates = count(&core, &|r| r["duplicate"] == true);
    let not_once = count(&core, &|r| r["effects"] != 1);
    let violations: u64 = rows.iter().filter_map(|r| r["violations"].as_u64()).sum();
    let d3 = core.iter().all(|r| r["same_reply"] == true && (old(r) || r["as_expected"] == true));
    let d4 = core.iter().filter(|r| old(r)).all(|r| r["as_expected"] == true);

    let mut table: BTreeMap<String, BTreeMap<String, [u64; 3]>> = BTreeMap::new();
    for r in &rows {
        let (tool, point) = (r["tool"].as_str().unwrap_or("?"), r["point"].as_str().unwrap_or("?"));
        let cell = table.entry(tool.into()).or_default().entry(point.into()).or_default();
        cell[0] += 1;
        cell[1] += r["effects"].as_u64().unwrap_or(0);
        cell[2] += u64::from(r["duplicate"] == true);
    }
    let second_effects = count(&new_key, &|r| r["effects"] == 2);
    let new_key_expected = new_key.iter().all(|r| r["as_expected"] == true && r["effects"] == 1);
    let mut passed = json!({
        "D1": duplicates == 0 && not_once == 0, "D2": violations == 0, "D3": d3, "D4": d4,
        "P7": second_effects == 0 && new_key_expected,
    });
    if !quick {
        // Says nothing about a small run.
        passed["D5"] = json!(killed_before >= 30 && killed_after >= 30);
    }
    let summary = json!({
        "seed": seed, "registered_size": !quick && core.len() == 1_380 && new_key.len() == 120,
        "cases": core.len(), "duplicates": duplicates, "not_exactly_once": not_once, "violations": violations,
        "random_kill": {
            "before_commit": killed_before, "after_commit": killed_after,
            "longest_delay_us": lab.longest.as_micros() as u64,
        },
        "new_key": {
            "cases": new_key.len(), "second_effects": second_effects, "as_expected": new_key_expected,
        },
        "cells": "tool -> point -> [cases, effects, duplicates]", "table": table,
        "passed": passed,
    });
    Ok((summary, rows))
}
