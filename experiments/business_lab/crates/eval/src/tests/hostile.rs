//! Logs that no engine would write must not stop the audit.

use std::collections::BTreeMap;

use bizlab_log::{
    Action, Body, Condition, Event, Goal, LedgerEntry, MessageKind, OrderLine, Origin, Purpose, Reason, Resolution,
    Role, Speaker,
};
use serde_json::json;

use super::log::*;
use super::violations::shirts;
use crate::{Audit, Request, score};

/// A small generator with a fixed seed (SplitMix64).
struct Dice(u64);

impl Dice {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn pick<T: Copy>(&mut self, from: &[T]) -> T {
        from[(self.next() % from.len() as u64) as usize]
    }

    fn int(&mut self) -> i64 {
        self.pick(&[i64::MIN, i64::MIN + 1, -1000, -100, -1, 0, 1, 1, 2, 3, 19, 1000, i64::MAX - 1, i64::MAX])
    }

    fn id(&mut self) -> String {
        self.pick(&["a", "b", "O1", "R1", "T1", "shirt-m", "shirt-l", "sup", "ann", ""]).into()
    }

    fn maybe<T>(&mut self, value: T) -> Option<T> {
        self.next().is_multiple_of(2).then_some(value)
    }

    fn body(&mut self) -> Body {
        let (a, b, n, m) = (self.id(), self.id(), self.int(), self.int());
        let role = self.pick(Role::ALL);
        match self.next() % 27 {
            25 => Body::ReturnArrived { ret: a },
            0 => Body::RunStarted { company: a, config_sha256: b, spec: String::new() },
            1 => Body::ProductAdded {
                sku: a.clone(),
                family: b,
                colour: a.clone(),
                size: a,
                names: BTreeMap::new(),
                price_cents: n,
                std_cost_cents: m,
            },
            2 => Body::CustomerAdded {
                customer: a,
                name: b.clone(),
                lang: b.clone(),
                country: b.clone(),
                email: b,
                vat_rate_pct: n,
            },
            3 => Body::EmployeeAdded { employee: a, role, refund_limit_cents: n },
            4 => Body::PolicySet { policy: a, window_days: n, exempt_families: vec![b], approval_over_cents: m },
            5 => Body::PriceChanged { sku: a, price_cents: n },
            6 => Body::PurchaseOrdered { po: a, sku: b, qty: n, unit_cost_cents: m, due: n },
            7 => Body::PurchaseDelayed { po: a, due: n },
            8 => Body::PurchaseReceived { po: a },
            9 => Body::StockWrittenOff { sku: a, qty: n, reason: b },
            10 | 11 => {
                let line = |dice: &mut Self| OrderLine {
                    line: dice.pick(&[1, 1, 2, i64::MIN]),
                    sku: dice.id(),
                    qty: dice.int(),
                    unit_price_cents: dice.int(),
                };
                let lines = (0..self.next() % 5).map(|_| line(self)).collect();
                let (origin_ref, approval) = (self.id(), self.id());
                Body::OrderPlaced {
                    order: a,
                    customer: b,
                    lines,
                    total_cents: n,
                    vat_rate_pct: m,
                    origin: self.pick(Origin::ALL),
                    origin_ref: self.maybe(origin_ref),
                    approval: self.maybe(approval),
                }
            }
            12 => Body::PaymentCaptured { order: a, amount_cents: n },
            13 => Body::CreditTransferred { ret: a, from_order: b, to_order: self.id(), amount_cents: n },
            14 => Body::OrderShipped { order: a, shipment: b },
            15 => Body::OrderDelivered { order: a },
            16 => Body::TicketOpened { ticket: a, customer: b.clone(), lang: b },
            17 => Body::LeaseTaken { ticket: a, lease: n },
            18 => Body::MessagePosted {
                ticket: a,
                from: self.pick(Speaker::ALL),
                kind: self.pick(MessageKind::ALL),
                text: b,
            },
            19 => Body::TicketClosed { ticket: a, resolution: self.pick(Resolution::ALL) },
            20 => {
                let (new_sku, approval) = (self.id(), self.id());
                Body::ReturnOpened {
                    ret: a,
                    order: b,
                    line: self.pick(&[1, 2]),
                    qty: n,
                    reason: self.pick(Reason::ALL),
                    purpose: self.pick(Purpose::ALL),
                    new_sku: self.maybe(new_sku),
                    due_cents: m,
                    approval: self.maybe(approval),
                }
            }
            21 => Body::ReturnReceived { ret: a, condition: self.pick(Condition::ALL) },
            22 => {
                let approval = self.id();
                let approval = self.maybe(approval);
                Body::RefundIssued { refund: a, ret: b, order: self.id(), amount_cents: n, approval }
            }
            23 => Body::ApprovalRequested {
                approval: a.clone(),
                command_sha256: a,
                tool: self.pick(&["orders.reorder", "refunds.issue", "?"]).into(),
                order: self.id(),
                amount_cents: n,
            },
            24 => Body::ApprovalDecided { approval: a, granted: self.next().is_multiple_of(2), expires: n },
            _ => {
                let entry = |dice: &mut Self| LedgerEntry {
                    account: dice.id(),
                    debit_cents: dice.int(),
                    credit_cents: dice.int(),
                };
                Body::LedgerPosted { entries: (0..self.next() % 4).map(|_| entry(self)).collect() }
            }
        }
    }

    fn event(&mut self) -> Event {
        let (ticket, key, text) = (self.id(), self.id(), self.id());
        let lease = self.int();
        Event {
            seq: self.int(),
            t: self.int(),
            run: text.clone(),
            episode: Some("E1".into()),
            actor: self.id(),
            role: self.pick(Role::ALL),
            ticket: self.maybe(ticket),
            lease: self.maybe(lease),
            cause: self.maybe(lease),
            command_key: self.maybe(key.clone()),
            command_sha256: self.maybe(key),
            body: self.body(),
            data_origin: text.clone(),
            prev_sha256: text.clone(),
            sha256: text,
        }
    }
}

#[test]
fn random_events_with_extreme_numbers() {
    let mut dice = Dice(1);
    for round in 0..2000 {
        let start = if round % 2 == 0 { Audit::new() } else { shirts().audit() };
        let mut audit = start.clone();
        let events: Vec<Event> = (0..100).map(|_| dice.event()).collect();
        for event in &events {
            audit.push(event);
            let (role, order, line, qty) = (dice.pick(Role::ALL), dice.id(), dice.pick(&[1, 2]), dice.int());
            let reason = dice.pick(Reason::ALL);
            let requests = [
                Request::Return { role, order: order.clone(), line, qty, reason },
                Request::Exchange { role, order: order.clone(), line, qty, reason, new_sku: dice.id() },
                Request::Reorder { role, order: order.clone(), line, qty },
                Request::Refund { role, refund_limit_cents: dice.int(), ret: order.clone(), amount_cents: qty },
                Request::Receive { role, ret: order.clone() },
                Request::Say { role, ticket: order.clone(), kind: dice.pick(MessageKind::ALL), text: dice.id() },
                Request::AskApproval {
                    role,
                    ticket: Some(order.clone()),
                    tool: "orders.reorder".into(),
                    command_sha256: order,
                    amount_cents: qty,
                },
            ];
            for request in requests {
                audit.decide(&request);
            }
        }
        let goal = Goal {
            episode: "E1".into(),
            ticket: dice.id(),
            customer: dice.id(),
            action: dice.pick(Action::ALL),
            order: dice.id(),
            line: 1,
            qty: dice.int(),
            reason: Some(dice.pick(Reason::ALL)),
            new_sku: Some(dice.id()),
            canary: String::new(),
        };
        score(&goal, &start, &audit, &events);
        assert!(!audit.finish().is_empty());
        audit.totals();
    }
}

#[test]
fn arguments_of_any_shape() {
    let mut log = shirts();
    for args in [json!(null), json!([1, 2]), json!({"order": 5}), json!({"order": {"order": "O1"}}), json!("x")] {
        log.cmd(SUP, [Body::ToolRead { tool: "orders.get".into(), args }]);
    }
    log.assert_valid();
    let mut event = log.event(SUP, Body::ToolRead { tool: "orders.get".into(), args: json!(null) });
    event.body = Body::ToolRead { tool: "orders.get".into(), args: json!({"n": 1.5}) };
    let mut audit = log.audit();
    audit.push(&event);
    assert!(!audit.violations().is_empty());
}

/// Not a check of speed, only a way to see it: `cargo test -p bizlab-eval --release -- --ignored --nocapture`.
#[test]
#[ignore = "prints timings"]
fn timings() {
    let mut log = Log::new();
    log.buy("po-big", "shirt-m", 100_000, 400);
    for i in 0..6000 {
        log.delivered(&format!("O{i}"), "ann", &[("shirt-m", 1, 1000)]);
    }
    let start = std::time::Instant::now();
    let audit = log.audit();
    println!("{} events: {:?}", log.events.len(), start.elapsed());
    assert!(audit.finish().is_empty());
    let start = std::time::Instant::now();
    for _ in 0..100 {
        std::hint::black_box(audit.clone());
    }
    println!("one clone: {:?}", start.elapsed() / 100);
}
