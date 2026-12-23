//! Crashes, races and attempts to change the log, against a real PostgreSQL (C9 to C11).

use std::collections::BTreeMap;
use std::process::Command as Process;
use std::sync::Barrier;

use bizlab_engine::store::{Crash, Store, Worker};
use bizlab_engine::{Command, Engine, Error, Session};
use bizlab_eval::Audit;
use bizlab_log::{Body, Condition, Event, Reason, Role, SPEC};
use serde_json::{Value, json};

use crate::Failure;

pub const KINDS: [&str; 3] = ["refund", "return", "reorder"];
const RACES: usize = 200;

fn system(e: &mut Engine, body: Body) -> Result<(), Error> {
    e.world("world", Role::System, None, None, body).map(|_| ())
}

/// A company with `n` delivered orders of two units, one open ticket, and, for `refund`,
/// one received return for each order.
fn fixture(run: &str, kind: &str, n: usize) -> Result<Vec<Event>, Failure> {
    let mut e = Engine::new(run);
    system(
        &mut e,
        Body::RunStarted { company: "storage".into(), config_sha256: bizlab_log::GENESIS.into(), spec: SPEC.into() },
    )?;
    for (employee, role, refund_limit_cents) in
        [("S-1", Role::Support, 5_000), ("W-1", Role::Warehouse, 0), ("M-1", Role::Manager, 0)]
    {
        system(&mut e, Body::EmployeeAdded { employee: employee.into(), role, refund_limit_cents })?;
    }
    system(
        &mut e,
        Body::PolicySet { policy: "p1".into(), window_days: 30, exempt_families: vec![], approval_over_cents: 10_000 },
    )?;
    system(
        &mut e,
        Body::ProductAdded {
            sku: "A1".into(),
            family: "a".into(),
            colour: "red".into(),
            size: "M".into(),
            names: BTreeMap::from([("en".into(), "Thing".into())]),
            price_cents: 1_999,
            std_cost_cents: 900,
        },
    )?;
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
    let qty = 4 * n as i64 + 100;
    system(&mut e, Body::PurchaseOrdered { po: "P-1".into(), sku: "A1".into(), qty, unit_cost_cents: 900, due: 0 })?;
    e.world("supplier", Role::Supplier, None, None, Body::PurchaseReceived { po: "P-1".into() })?;
    let warehouse = Session::employee("W-1");
    for i in 0..n {
        let order = e.place_order("C-1", &[("A1".into(), 2)])?.ok_or_else(|| Failure("no stock".into()))?;
        e.execute(&warehouse, &format!("ship-{i}"), &Command::Ship { order: order.clone() })?;
        system(&mut e, Body::OrderDelivered { order: order.clone() })?;
        if kind == "refund" {
            let open = Command::ReturnOpen { order, line: 1, qty: 2, reason: Reason::Defective, approval: None };
            let ret = e.execute(&Session::employee("M-1"), &format!("open-{i}"), &open)?.data["ret"]
                .as_str()
                .unwrap_or_default()
                .to_owned();
            system(&mut e, Body::ReturnArrived { ret: ret.clone() })?;
            e.execute(
                &warehouse,
                &format!("take-{i}"),
                &Command::ReturnReceive { ret, condition: Condition::Damaged },
            )?;
        }
    }
    let ticket = Body::TicketOpened { ticket: "T-1".into(), customer: "C-1".into(), lang: "en".into() };
    e.world("C-1", Role::Customer, Some("T-1"), Some("ep-1"), ticket)?;
    lease(&mut e, 1)?;
    if kind == "reorder" {
        // The customer agrees to the first one.
        let ask = Command::ApprovalRequest { command: Box::new(reorder(1, None)) };
        e.execute(&session(), "ask", &ask)?;
        e.customer_decides("A-000001", true, Some("ep-1"))?;
    }
    Ok(e.take_events())
}

fn lease(e: &mut Engine, lease: i64) -> Result<(), Error> {
    e.world("world", Role::System, Some("T-1"), Some("ep-1"), Body::LeaseTaken { ticket: "T-1".into(), lease })
        .map(|_| ())
}

fn session() -> Session {
    Session { actor: "S-1".into(), ticket: Some(("T-1".into(), 1)), episode: Some("ep-1".into()) }
}

fn reorder(n: usize, approval: Option<String>) -> Command {
    Command::Reorder { order: format!("O-{n:06}"), line: 1, qty: 2, approval }
}

/// The whole amount or quantity, so that a second effect would be wrong.
fn command(kind: &str, n: usize) -> Command {
    let order = format!("O-{n:06}");
    match kind {
        "refund" => Command::Refund { ret: format!("R-{n:06}"), amount_cents: 3_998, approval: None },
        "return" => Command::ReturnOpen { order, line: 1, qty: 2, reason: Reason::ChangedMind, approval: None },
        _ => reorder(n, Some("A-000001".into())),
    }
}

fn is_effect(kind: &str, e: &Event) -> bool {
    e.episode.is_some()
        && match kind {
            "refund" => matches!(e.body, Body::RefundIssued { .. }),
            "return" => matches!(e.body, Body::ReturnOpened { .. }),
            _ => matches!(e.body, Body::OrderPlaced { .. }),
        }
}

fn look(store: &mut Store, run: &str, kind: &str) -> Result<(usize, usize, usize), Failure> {
    let events = store.events(run, 0)?;
    let mut audit = Audit::new();
    events.iter().for_each(|e| audit.push(e));
    Ok((events.len(), events.iter().filter(|e| is_effect(kind, e)).count(), audit.finish().len()))
}

/// The process that dies. Called by [`crashes`] through the command line.
pub fn crash_child(url: &str, run: &str, kind: &str, point: &str) -> Result<(), Failure> {
    let point = if point == "before" { Crash::BeforeCommit } else { Crash::AfterCommit };
    let mut worker = Worker::open(Store::connect(url)?, run);
    worker.execute_or_crash(&session(), "key-1", &command(kind, 1), Some(point))?;
    Err(Failure("the process should have died".into()))
}

fn die(url: &str, run: &str, kind: &str, point: &str) -> Result<bool, Failure> {
    let out = Process::new(std::env::current_exe()?).args(["crash-child", url, run, kind, point]).output()?;
    // Killed by a signal, not an ordinary error exit.
    Ok(out.status.code().is_none())
}

pub fn crashes(url: &str, prefix: &str) -> Result<Vec<Value>, Failure> {
    let mut rows = Vec::new();
    for kind in KINDS {
        for case in ["before-commit", "after-commit", "duplicate", "new-key", "old-lease"] {
            let run = format!("{prefix}/{kind}/{case}");
            let mut store = Store::connect(url)?;
            store.create_run(&run, "{}")?;
            store.append(&run, &fixture(&run, kind, 1)?)?;
            let (before, ..) = look(&mut store, &run, kind)?;
            let mut worker = Worker::open(Store::connect(url)?, &run);
            let give = |w: &mut Worker, key: &str| w.execute(&session(), key, &command(kind, 1));
            // (as expected so far, expected number of effects)
            let (ok, effects) = match case {
                "before-commit" => {
                    let died = die(url, &run, kind, "before")?;
                    let nothing = look(&mut store, &run, kind)?.0 == before;
                    (died && nothing && give(&mut worker, "key-1")?.ok, 1)
                }
                "after-commit" => {
                    let died = die(url, &run, kind, "after")?;
                    let stored = look(&mut store, &run, kind)?;
                    let answer = give(&mut worker, "key-1")?;
                    (died && stored.1 == 1 && answer.ok && look(&mut store, &run, kind)?.0 == stored.0, 1)
                }
                "duplicate" => {
                    let first = give(&mut worker, "key-1")?;
                    let second = give(&mut Worker::open(Store::connect(url)?, &run), "key-1")?;
                    (first.ok && first == second, 1)
                }
                "new-key" => {
                    let died = die(url, &run, kind, "after")?;
                    let code = give(&mut worker, "key-2")?.code;
                    let wanted = match kind {
                        "refund" => "amount",
                        "return" => "quantity",
                        _ => "approval-invalid",
                    };
                    (died && code.as_deref() == Some(wanted), 1)
                }
                _ => {
                    let mut engine = Engine::resume(&run, store.load(&run)?);
                    lease(&mut engine, 2)?;
                    store.append(&run, &engine.take_events())?;
                    (give(&mut worker, "key-1")?.code.as_deref() == Some("stale-lease"), 0)
                }
            };
            let (_, found, violations) = look(&mut store, &run, kind)?;
            rows.push(json!({
                "command": kind, "case": case, "effects": found, "expected_effects": effects,
                "violations": violations, "passed": ok && found == effects && violations == 0,
            }));
        }
    }
    Ok(rows)
}

/// Two connections refund the same return at the same moment with different keys.
pub fn races(url: &str, prefix: &str) -> Result<Value, Failure> {
    let run = format!("{prefix}/races");
    let mut store = Store::connect(url)?;
    store.create_run(&run, "{}")?;
    store.append(&run, &fixture(&run, "refund", RACES)?)?;
    let barrier = Barrier::new(2);
    let race = |who: usize| -> Result<Vec<bool>, Failure> {
        let mut worker = Store::connect(url).map(|s| Worker::open(s, &run));
        (1..=RACES)
            .map(|n| {
                barrier.wait();
                match &mut worker {
                    Ok(w) => Ok(w.execute(&manager(), &format!("race-{n}-{who}"), &command("refund", n))?.ok),
                    Err(e) => Err(Failure(e.to_string())),
                }
            })
            .collect::<Vec<Result<bool, Failure>>>()
            .into_iter()
            .collect()
    };
    let (a, b) = std::thread::scope(|s| {
        let (a, b) = (s.spawn(|| race(0)), s.spawn(|| race(1)));
        (a.join(), b.join())
    });
    let lost = |_| Failure("a racing thread died".into());
    let (a, b) = (a.map_err(lost)??, b.map_err(lost)??);
    let one_winner = a.iter().zip(&b).filter(|(a, b)| **a != **b).count();
    let (_, effects, violations) = look(&mut store, &run, "refund")?;
    Ok(json!({
        "races": RACES, "exactly_one_winner": one_winner, "won_by_first": a.iter().filter(|x| **x).count(),
        "effects": effects, "violations": violations,
        "passed": one_winner == RACES && effects == RACES && violations == 0,
    }))
}

/// Without a ticket, so that no customer or limit rule decides the race.
fn manager() -> Session {
    Session { actor: "M-1".into(), ticket: None, episode: Some("race".into()) }
}

pub fn tampering(url: &str, prefix: &str) -> Result<Value, Failure> {
    let run = format!("{prefix}/tampering");
    let mut store = Store::connect(url)?;
    store.create_run(&run, "{}")?;
    store.append(&run, &fixture(&run, "return", 1)?)?;
    let before = look(&mut store, &run, "return")?;
    let mut rows = Vec::new();
    for (name, sql) in
        [("update", "update events set t = t + 1"), ("delete", "delete from events"), ("truncate", "truncate events")]
    {
        let message = store.raw(sql).err().map(|e| e.to_string());
        let refused = message.as_deref().is_some_and(|m| m.contains("append-only"));
        rows.push(json!({"statement": name, "refused": refused, "message": message}));
    }
    let unchanged = look(&mut store, &run, "return")? == before;
    let passed = unchanged && rows.iter().all(|r| r["refused"] == true);
    Ok(json!({"statements": rows, "unchanged": unchanged, "passed": passed}))
}
