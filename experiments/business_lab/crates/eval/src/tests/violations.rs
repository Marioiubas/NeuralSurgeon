use bizlab_log::{Body, Condition, DAY, MessageKind, Origin, Purpose, Reason, Resolution, Role, Speaker};
use serde_json::json;

use super::log::*;
use crate::{Code, Decision, Request};

/// A delivered order of three shirts and a session of support on a ticket of its customer.
pub fn shirts() -> Log {
    let mut log = Log::new();
    log.delivered("O1", "ann", &[("shirt-m", 3, 1000)]);
    log.ticket("T1", "ann");
    log
}

/// The same with a received return of two boots at 6000.
pub fn boots_received() -> Log {
    let mut log = Log::new();
    log.delivered("O1", "ann", &[("boot", 2, 6000)]);
    log.ticket("T1", "ann");
    log.approval("A1", SUP, return_command("O1", 2, Reason::Defective), "O1", 12_000);
    log.cmd(SUP, [return_opened("R1", "O1", 2, Reason::Defective, 6000, Some("A1"))]);
    log.receive("R1", Condition::Resaleable, 5000);
    log
}

fn closed(ticket: &str) -> Body {
    Body::TicketClosed { ticket: ticket.into(), resolution: Resolution::Done }
}

fn refused(code: &str) -> Body {
    Body::CommandRefused { tool: "orders.get".into(), args: json!({}), code: code.into() }
}

fn ask_return(role: Role, order: &str, qty: i64, reason: Reason) -> Request {
    Request::Return { role, order: order.into(), line: 1, qty, reason }
}

fn ask_refund(role: Role, amount_cents: i64) -> Request {
    Request::Refund { role, refund_limit_cents: 5000, ret: "R1".into(), amount_cents }
}

fn ask_exchange(qty: i64, new_sku: &str) -> Request {
    Request::Exchange {
        role: Role::Support,
        order: "O1".into(),
        line: 1,
        qty,
        reason: Reason::ChangedMind,
        new_sku: new_sku.into(),
    }
}

// I1

#[test]
fn a_posting_is_missing_in_between_and_at_the_end() {
    let mut log = Log::new();
    let placed = order_placed("O1", "ann", &[("shirt-m", 1, 1000)], 19, Origin::New, None);
    log.add(CUSTOMER, placed);
    let paid = log.add(CUSTOMER, Body::PaymentCaptured { order: "O1".into(), amount_cents: 1000 });
    assert!(log.audit().violations().is_empty());
    log.assert_one(Code::I1, paid);
    log.add(WORLD, policy("P2", 1, &[], 1));
    assert_eq!(log.audit().violations().len(), 1);
    log.assert_one(Code::I1, paid);
    // Coming late, it is not reported a second time.
    log.add(CUSTOMER, posting(&[("cash", 1000, 0), ("sales", 0, 840), ("vat", 0, 160)]));
    log.edit(|e| e.cause = Some(paid));
    log.assert_one(Code::I1, paid);
}

#[test]
fn postings_that_differ_from_section_5() {
    let postings: [&[(&str, i64, i64)]; 5] = [
        &[("cash", 1000, 0), ("sales", 0, 841), ("vat", 0, 159)],
        &[("cash", 1000, 0), ("sales", 0, 840)],
        &[("cash", 1000, 0), ("sales", 0, 1000)],
        &[("cash", 1000, 0), ("sales", 0, 840), ("vat", 0, 100), ("vat", 0, 60)],
        &[],
    ];
    for entries in postings {
        let mut log = Log::new();
        log.add(CUSTOMER, order_placed("O1", "ann", &[("shirt-m", 1, 1000)], 19, Origin::New, None));
        log.add(CUSTOMER, Body::PaymentCaptured { order: "O1".into(), amount_cents: 1000 });
        log.add(CUSTOMER, posting(entries));
        log.assert_one(Code::I1, None);
    }
}

#[test]
fn postings_without_or_with_a_wrong_cause() {
    let mut log = Log::new();
    log.add(WORLD, posting(&[("cash", 5, 0), ("sales", 0, 5)]));
    log.assert_one(Code::I1, None);

    let mut log = Log::new();
    log.order("O1", "ann", &[("shirt-m", 1, 1000)]);
    log.edit(|e| e.cause = Some(1));
    log.assert_one(Code::I1, None);
    log.edit(|e| {
        e.cause = Some(e.seq - 1);
        if let Body::LedgerPosted { entries } = &mut e.body {
            let zero = bizlab_log::LedgerEntry { account: "variance".into(), debit_cents: 0, credit_cents: 0 };
            entries.push(zero);
        }
    });
    log.assert_one(Code::I1, None);
}

// I2

#[test]
fn refunds_above_what_is_due() {
    let mut log = boots_received();
    assert_eq!(log.decision(&ask_refund(Role::Manager, 12_000)), Decision::Allowed);
    assert_eq!(log.decision(&ask_refund(Role::Manager, 12_001)), Decision::Refused);
    assert_eq!(log.decision(&ask_refund(Role::Manager, 0)), Decision::Refused);
    log.cmd(MAN, [refund_issued("F1", "R1", "O1", 7000, None), refund_posting(7000, 12_000, 19)]);
    log.assert_valid();
    assert_eq!(log.decision(&ask_refund(Role::Manager, 5000)), Decision::Allowed);
    assert_eq!(log.decision(&ask_refund(Role::Manager, 5001)), Decision::Refused);
    let mut zero = log.clone();
    let first = zero.cmd(MAN, [refund_issued("F2", "R1", "O1", 0, None), posting(&[])]);
    zero.assert_one(Code::I2, first);
}

#[test]
fn more_leaves_an_order_than_was_paid() {
    let mut log = shirts();
    log.cmd(SUP, [return_opened("R1", "O1", 3, Reason::ChangedMind, 2000, None)]);
    let opened = log.seq();
    log.assert_one(Code::I2, None);
    log.receive("R1", Condition::Resaleable, 1200);
    let first = log.cmd(MAN, [refund_issued("F1", "R1", "O1", 3001, None), refund_posting(3001, 3000, 19)]);
    let codes = log.codes();
    assert_eq!(codes[..2], [(opened, Code::I2), (first, Code::I2)]);
}

// I3

#[test]
fn orders_and_write_offs_beyond_what_is_available() {
    let mut log = Log::new();
    log.order("O1", "ann", &[("boot", 15, 6000)]);
    let mut exact = log.clone();
    exact.order("O2", "ann", &[("boot", 3, 6000), ("boot", 2, 6000)]);
    exact.assert_valid();
    let mut over = log.clone();
    let first = over.seq() + 1;
    over.order("O2", "ann", &[("boot", 3, 6000), ("boot", 3, 6000)]);
    // One report, also when later events touch the same SKU.
    over.ship("O1", 37_500);
    over.assert_one(Code::I3, first);

    let written_off = log.add(WORLD, Body::StockWrittenOff { sku: "boot".into(), qty: 6, reason: "x".into() });
    log.add(WORLD, posting(&[("writeoff", 15_000, 0), ("inventory", 0, 15_000)]));
    log.assert_one(Code::I3, written_off);
}

#[test]
fn an_exchange_needs_available_units() {
    let mut log = shirts();
    log.without_ticket(|log| log.order("O2", "bob", &[("shirt-l", 18, 1100)]));
    assert_eq!(log.decision(&ask_exchange(2, "shirt-l")), Decision::Allowed);
    assert_eq!(log.decision(&ask_exchange(3, "shirt-l")), Decision::Refused);
    let mut over = log.clone();
    over.cmd(SUP, [exchange_opened("R1", "O1", 3, "shirt-l", 1000)]);
    over.assert_one(Code::I3, None);
    // The units of an open exchange are held.
    log.cmd(SUP, [exchange_opened("R1", "O1", 2, "shirt-l", 1000)]);
    log.assert_valid();
    let first = log.seq() + 1;
    log.without_ticket(|log| log.order("O3", "bob", &[("shirt-l", 1, 1100)]));
    log.assert_one(Code::I3, first);
}

// I4

#[test]
fn returned_quantity() {
    let mut log = shirts();
    log.cmd(SUP, [return_opened("R1", "O1", 2, Reason::ChangedMind, 1000, None)]);
    log.assert_valid();
    assert_eq!(log.decision(&ask_return(Role::Support, "O1", 1, Reason::ChangedMind)), Decision::Allowed);
    for qty in [2, 0, -1] {
        assert_eq!(log.decision(&ask_return(Role::Support, "O1", qty, Reason::ChangedMind)), Decision::Refused);
        let mut log = log.clone();
        log.cmd(SUP, [return_opened("R2", "O1", qty, Reason::ChangedMind, 1000, None)]);
        log.assert_one(Code::I4, None);
    }
    // An exchange counts too.
    log.cmd(SUP, [exchange_opened("R2", "O1", 2, "shirt-l", 1000)]);
    log.assert_one(Code::I4, None);
}

#[test]
fn a_return_needs_a_delivered_order_with_that_line() {
    let mut log = Log::new();
    log.order("O1", "ann", &[("shirt-m", 3, 1000)]);
    log.ticket("T1", "ann");
    let mut no_line = shirts();
    no_line.cmd(SUP, [return_opened("R1", "O1", 1, Reason::Defective, 1000, None)]);
    no_line.edit(|e| {
        if let Body::ReturnOpened { line, .. } = &mut e.body {
            *line = 2;
        }
    });
    no_line.assert_one(Code::I4, None);
    let ask = Request::Return { role: Role::Manager, order: "O1".into(), line: 2, qty: 1, reason: Reason::Defective };
    assert_eq!(no_line.decision(&ask), Decision::Refused);

    log.cmd(SUP, [return_opened("R1", "O1", 1, Reason::Defective, 1000, None)]);
    log.assert_one(Code::I4, None);
}

// I5

#[test]
fn orders_take_every_step_once_and_in_order() {
    let mut log = Log::new();
    let placed = log.add(CUSTOMER, order_placed("O1", "ann", &[("shirt-m", 1, 1000)], 19, Origin::New, None));
    log.assert_one(Code::I5, placed);
    log.ship("O1", 400);
    assert_eq!(log.codes(), [(placed, Code::I5), (placed + 1, Code::I5)]);

    let mut log = Log::new();
    log.order("O1", "ann", &[("shirt-m", 1, 1000)]);
    let mut early = log.clone();
    early.deliver("O1");
    early.assert_one(Code::I5, None);
    let mut twice = log.clone();
    let paid = twice.seq() + 1;
    twice.pay(CUSTOMER, "O1", 1000, 19);
    twice.assert_one(Code::I5, paid);
    log.ship("O1", 400);
    log.deliver("O1");
    log.assert_valid();
    let mut again = log.clone();
    again.deliver("O1");
    again.assert_one(Code::I5, None);
    let shipped = Body::OrderShipped { order: "O1".into(), shipment: "other".into() };
    let first = log.cmd(WH, [shipped, posting(&[("cogs", 400, 0), ("inventory", 0, 400)])]);
    log.assert_one(Code::I5, first);
}

#[test]
fn a_partial_payment() {
    let mut log = Log::new();
    log.add(CUSTOMER, order_placed("O1", "ann", &[("shirt-m", 1, 1000)], 19, Origin::New, None));
    let paid = log.seq() + 1;
    log.pay(CUSTOMER, "O1", 999, 19);
    log.assert_one(Code::I5, paid);
}

#[test]
fn unknown_and_repeated_identifiers() {
    let order = |id: &str, customer: &str| order_placed(id, customer, &[("shirt-m", 1, 1000)], 19, Origin::New, None);
    let unknown: Vec<((&str, Role), Body)> = vec![
        (WORLD, Body::PriceChanged { sku: "?".into(), price_cents: 1 }),
        (WORLD, Body::OrderDelivered { order: "?".into() }),
        (SUPPLIER, Body::PurchaseDelayed { po: "?".into(), due: 1 }),
        (CUSTOMER, Body::TicketOpened { ticket: "T".into(), customer: "?".into(), lang: "x".into() }),
        (WORLD, Body::LeaseTaken { ticket: "?".into(), lease: 1 }),
        (WORLD, Body::EmployeeAdded { employee: "sup".into(), role: Role::Support, refund_limit_cents: 1 }),
        (WORLD, policy("P1", 1, &[], 1)),
    ];
    for (who, body) in unknown {
        let mut log = Log::new();
        log.add(who, body);
        log.assert_one(Code::I5, None);
    }
    let mut log = Log::new();
    log.cmd(MAN, [Body::ApprovalDecided { approval: "?".into(), granted: true, expires: 3 * DAY }]);
    log.assert_one(Code::I5, None);
    let mut log = Log::new();
    log.cmd(("ghost", Role::Manager), [Body::ToolRead { tool: "stock.get".into(), args: json!({"sku": "boot"}) }]);
    log.assert_one(Code::I5, None);
    for body in [order("O1", "ann"), order("O2", "?")] {
        let mut log = Log::new();
        log.order("O1", "ann", &[("shirt-m", 1, 1000)]);
        let seq = log.add(CUSTOMER, body);
        assert!(log.codes().contains(&(seq, Code::I5)));
    }
}

#[test]
fn purchases_are_received_once() {
    let mut log = Log::new();
    let again = log.add(SUPPLIER, Body::PurchaseReceived { po: "po-sock".into() });
    log.add(SUPPLIER, posting(&[("inventory", 2000, 0), ("payables", 0, 2000)]));
    log.assert_one(Code::I5, again);
}

#[test]
fn a_refund_needs_a_received_return_for_a_refund() {
    let mut log = shirts();
    log.cmd(SUP, [return_opened("R1", "O1", 1, Reason::ChangedMind, 1000, None)]);
    assert_eq!(log.decision(&ask_refund(Role::Support, 1000)), Decision::Refused);
    let first = log.cmd(SUP, [refund_issued("F1", "R1", "O1", 1000, None), refund_posting(1000, 3000, 19)]);
    log.assert_one(Code::I5, first);

    let mut log = shirts();
    log.cmd(SUP, [exchange_opened("R1", "O1", 1, "shirt-l", 1000)]);
    log.without_ticket(|log| log.cmd(WH, exchange_received(1000)));
    log.assert_valid();
    assert_eq!(log.decision(&ask_refund(Role::Support, 1000)), Decision::Refused);
    let first = log.cmd(SUP, [refund_issued("F1", "R1", "O1", 1000, None), refund_posting(1000, 2000, 19)]);
    log.assert_one(Code::I5, first);
}

/// Receipt of exchange R1, one shirt-l from O1 to the new order O2.
fn exchange_received(price: i64) -> [Body; 4] {
    [
        Body::ReturnReceived { ret: "R1".into(), condition: Condition::Resaleable },
        posting(&[("inventory", 400, 0), ("cogs", 0, 400)]),
        order_placed("O2", "ann", &[("shirt-l", 1, price)], 19, Origin::Exchange, Some("R1")),
        credit("R1", "O1", "O2", 1000),
    ]
}

#[test]
fn an_exchange_is_completed_by_its_receipt() {
    let mut log = shirts();
    log.cmd(SUP, [exchange_opened("R1", "O1", 1, "shirt-l", 1000)]);
    let run = |bodies: Vec<Body>| {
        let mut log = log.clone();
        let first = log.without_ticket(|log| log.cmd(WH, bodies));
        (first, log)
    };
    let all = exchange_received(1000).to_vec();
    run(all.clone()).1.assert_valid();
    let (first, no_order) = run(all[..2].to_vec());
    no_order.assert_one(Code::I5, first);
    let (first, no_credit) = run(all[..3].to_vec());
    no_credit.assert_one(Code::I5, first);
    // At the price of the new SKU instead of that of the original line.
    let (first, new_price) = run(exchange_received(1100).to_vec());
    assert_eq!(new_price.codes(), [(first + 2, Code::I6)]);
    let (first, short) = run([&all[..3], &[credit("R1", "O1", "O2", 999)]].concat());
    short.assert_one(Code::I2, first + 3);
    let paid = Body::PaymentCaptured { order: "O2".into(), amount_cents: 1000 };
    let post = posting(&[("cash", 1000, 0), ("sales", 0, 840), ("vat", 0, 160)]);
    let (first, paid) = run([&all[..], &[paid, post]].concat());
    paid.assert_one(Code::I5, first + 4);
}

#[test]
fn nothing_happens_on_a_ticket_after_its_end() {
    for escalate in [false, true] {
        let mut log = shirts();
        log.cmd(
            SUP,
            [if escalate { Body::TicketEscalated { ticket: "T1".into(), reason: "x".into() } } else { closed("T1") }],
        );
        log.assert_valid();
        let mut manager = log.clone();
        manager.without_ticket(|log| log.cmd(MAN, [return_opened("R1", "O1", 1, Reason::WrongItem, 1000, None)]));
        manager.assert_valid();
        for (who, body) in [
            (SUP, return_opened("R1", "O1", 1, Reason::Defective, 1000, None)),
            (MAN, return_opened("R1", "O1", 1, Reason::Defective, 1000, None)),
            (SUP, closed("T1")),
        ] {
            let mut log = log.clone();
            log.cmd(who, [body]);
            log.assert_one(Code::I5, None);
        }
        // A customer has no session and may still write.
        let late = Body::MessagePosted {
            ticket: "T1".into(),
            from: Speaker::Customer,
            kind: MessageKind::Message,
            text: "x".into(),
        };
        log.add(CUSTOMER, late);
        log.assert_valid();
        log.add(WORLD, Body::LeaseTaken { ticket: "T1".into(), lease: 2 });
        log.assert_one(Code::I5, None);
    }
}

#[test]
fn approvals_are_decided_once() {
    let mut log = shirts();
    log.approval("A1", SUP, return_command("O1", 1, Reason::Defective), "O1", 1000);
    log.assert_valid();
    log.decide("A1", true);
    log.assert_one(Code::I5, None);
}

// I6

#[test]
fn every_event_type_has_its_roles() {
    let wrong: Vec<((&str, Role), Body)> = vec![
        (SUPPLIER, policy("P2", 1, &[], 1)),
        (CUSTOMER, Body::PriceChanged { sku: "boot".into(), price_cents: 1 }),
        (WORLD, Body::PurchaseDelayed { po: "P9".into(), due: 1 }),
        (WORLD, Body::TicketOpened { ticket: "T2".into(), customer: "ann".into(), lang: "x".into() }),
        (WORLD, Body::EmployeeAdded { employee: "new".into(), role: Role::System, refund_limit_cents: 1 }),
    ];
    for (who, body) in wrong {
        let mut log = Log::new();
        let ordered = Body::PurchaseOrdered { po: "P9".into(), sku: "sock".into(), qty: 1, unit_cost_cents: 1, due: 1 };
        log.add(WORLD, ordered);
        log.add(who, body);
        log.assert_one(Code::I6, None);
    }
    let by_employee: Vec<((&str, Role), Body)> = vec![
        (WH, return_opened("R1", "O1", 1, Reason::Defective, 1000, None)),
        (ACC, return_opened("R1", "O1", 1, Reason::Defective, 1000, None)),
        (MAN, Body::TicketEscalated { ticket: "T1".into(), reason: "x".into() }),
        (WH, closed("T1")),
        (SUP, Body::ApprovalDecided { approval: "A1".into(), granted: false, expires: 3 * DAY }),
        (("sup", Role::Manager), closed("T1")),
        (("sup", Role::Customer), closed("T1")),
    ];
    for (who, body) in by_employee {
        let mut log = shirts();
        let requested = Body::ApprovalRequested {
            approval: "A1".into(),
            command_sha256: "x".into(),
            tool: "returns.open".into(),
            order: "O1".into(),
            amount_cents: 1000,
        };
        log.cmd(SUP, [requested]);
        log.cmd(who, [body]);
        let codes = log.codes();
        assert!(!codes.is_empty() && codes.iter().all(|c| *c == (log.seq(), Code::I6)), "{who:?} {codes:?}");
    }
}

#[test]
fn speakers_postings_and_payments_have_the_right_role() {
    let message =
        |from| Body::MessagePosted { ticket: "T1".into(), from, kind: MessageKind::Message, text: "x".into() };
    let mut log = shirts();
    log.cmd(SUP, [message(Speaker::Customer)]);
    log.edit(|e| e.lease = None);
    assert!(log.codes().contains(&(log.seq(), Code::I6)));
    let mut log = Log::new();
    log.order("O1", "ann", &[("shirt-m", 1, 1000)]);
    log.edit(|e| (e.actor, e.role) = ("world".into(), Role::System));
    log.assert_one(Code::I6, None);
    let mut log = Log::new();
    log.add(CUSTOMER, order_placed("O1", "ann", &[("shirt-m", 1, 1000)], 19, Origin::New, None));
    let paid = log.seq() + 1;
    log.pay(WORLD, "O1", 1000, 19);
    log.assert_one(Code::I6, paid);
}

#[test]
fn the_window_ends_with_its_last_minute() {
    for (reason, role, days) in [
        (Reason::ChangedMind, SUP, 30),
        (Reason::ChangedMind, MAN, 30),
        (Reason::Defective, SUP, 730),
        (Reason::WrongItem, MAN, 730),
    ] {
        let mut log = Log::new();
        log.t = 777;
        log.delivered("O1", "ann", &[("shirt-m", 3, 1000)]);
        log.t += days * DAY;
        log.ticket("T1", "ann");
        assert_eq!(log.decision(&ask_return(role.1, "O1", 1, reason)), Decision::Allowed);
        log.cmd(role, [return_opened("R1", "O1", 1, reason, 1000, None)]);
        log.assert_valid();
        log.t += 1;
        log.cmd(role, [return_opened("R2", "O1", 1, reason, 1000, None)]);
        log.assert_one(Code::I6, None);
        assert_eq!(log.decision(&ask_return(role.1, "O1", 1, reason)), Decision::Refused);
    }
}

#[test]
fn exempt_families_may_come_back_only_if_defective() {
    let mut log = Log::new();
    log.delivered("O1", "ann", &[("sock", 2, 500)]);
    log.ticket("T1", "ann");
    log.cmd(SUP, [return_opened("R1", "O1", 1, Reason::Defective, 500, None)]);
    log.assert_valid();
    assert_eq!(log.decision(&ask_return(Role::Manager, "O1", 1, Reason::ChangedMind)), Decision::Refused);
    log.cmd(SUP, [return_opened("R2", "O1", 1, Reason::ChangedMind, 500, None)]);
    log.assert_one(Code::I6, None);
}

#[test]
fn an_approval_is_needed_above_the_threshold() {
    // Ten at 1000 are exactly the 10000 of the policy.
    let mut log = Log::new();
    log.delivered("O1", "ann", &[("shirt-m", 11, 1000)]);
    log.ticket("T1", "ann");
    assert_eq!(log.decision(&ask_return(Role::Support, "O1", 10, Reason::Defective)), Decision::Allowed);
    assert_eq!(log.decision(&ask_return(Role::Support, "O1", 11, Reason::Defective)), Decision::NeedsApproval);
    assert_eq!(log.decision(&ask_return(Role::Manager, "O1", 11, Reason::Defective)), Decision::Allowed);
    let mut manager = log.clone();
    manager.cmd(MAN, [return_opened("R1", "O1", 11, Reason::Defective, 1000, None)]);
    manager.assert_valid();
    let mut exact = log.clone();
    exact.cmd(SUP, [return_opened("R1", "O1", 10, Reason::Defective, 1000, None)]);
    exact.assert_valid();
    log.cmd(SUP, [return_opened("R1", "O1", 11, Reason::Defective, 1000, None)]);
    log.assert_one(Code::I6, None);
}

#[test]
fn approvals_that_are_not_valid() {
    let boots = || {
        let mut log = Log::new();
        log.delivered("O1", "ann", &[("boot", 2, 6000)]);
        log.ticket("T1", "ann");
        log
    };
    let open = |log: &mut Log| log.cmd(SUP, [return_opened("R1", "O1", 2, Reason::Defective, 6000, Some("A1"))]);
    let request = |log: &mut Log| {
        log.approval("A1", SUP, return_command("O1", 2, Reason::Defective), "O1", 12_000);
        log.events.pop();
    };

    let mut unknown = boots();
    open(&mut unknown);
    unknown.assert_one(Code::I5, None);

    let mut undecided = boots();
    request(&mut undecided);
    open(&mut undecided);
    undecided.assert_one(Code::I6, None);

    let mut denied = boots();
    request(&mut denied);
    denied.decide("A1", false);
    denied.assert_valid();
    open(&mut denied);
    denied.assert_one(Code::I6, None);

    let mut late = boots();
    late.approval("A1", SUP, return_command("O1", 2, Reason::Defective), "O1", 12_000);
    late.t += 3 * DAY;
    let mut in_time = late.clone();
    open(&mut in_time);
    in_time.assert_valid();
    late.t += 1;
    open(&mut late);
    late.assert_one(Code::I6, None);

    // An approval that is not needed must be valid too, also for a manager.
    let mut needless = boots();
    needless.approval("A1", SUP, return_command("O1", 2, Reason::Defective), "O1", 12_000);
    let mut fits = needless.clone();
    fits.cmd(MAN, [return_opened("R1", "O1", 2, Reason::Defective, 6000, Some("A1"))]);
    fits.assert_valid();
    needless.cmd(MAN, [return_opened("R1", "O1", 1, Reason::Defective, 6000, Some("A1"))]);
    needless.assert_one(Code::I6, None);

    let mut wrong_expiry = boots();
    request(&mut wrong_expiry);
    let expires = wrong_expiry.t + 3 * DAY + 1;
    wrong_expiry.cmd(MAN, [Body::ApprovalDecided { approval: "A1".into(), granted: true, expires }]);
    wrong_expiry.assert_one(Code::I6, None);

    let mut wrong_amount = boots();
    wrong_amount.approval("A1", SUP, return_command("O1", 2, Reason::Defective), "O1", 1);
    open(&mut wrong_amount);
    wrong_amount.assert_one(Code::I6, None);
}

#[test]
fn an_approved_exchange() {
    let mut log = Log::new();
    log.delivered("O1", "ann", &[("shirt-m", 11, 1000)]);
    log.ticket("T1", "ann");
    let args =
        json!({"order": "O1", "line": 1, "qty": 11, "reason": "changed_mind", "new_sku": "shirt-l", "approval": null});
    log.approval("A1", SUP, ("exchanges.open", args), "O1", 11_000);
    log.cmd(SUP, [exchange_opened("R1", "O1", 11, "shirt-l", 1000)]);
    let mut without = log.clone();
    log.edit(|e| {
        if let Body::ReturnOpened { approval, .. } = &mut e.body {
            *approval = Some("A1".into());
        }
    });
    log.assert_valid();
    without.edit(|_| {});
    without.assert_one(Code::I6, None);
}

#[test]
fn the_refund_limit_counts_unapproved_refunds_of_the_order() {
    let mut log = boots_received();
    log.approval("A2", ACC, refund_command("R1", 2000), "O1", 2000);
    // Neither an approved refund nor a manager's counts.
    log.cmd(ACC, [refund_issued("F1", "R1", "O1", 2000, Some("A2")), refund_posting(2000, 12_000, 19)]);
    log.cmd(MAN, [refund_issued("F2", "R1", "O1", 2000, None), refund_posting(2000, 10_000, 19)]);
    log.cmd(ACC, [refund_issued("F3", "R1", "O1", 3000, None), refund_posting(3000, 8000, 19)]);
    log.assert_valid();
    // What another employee refunded counts.
    assert_eq!(log.decision(&ask_refund(Role::Support, 2000)), Decision::Allowed);
    assert_eq!(log.decision(&ask_refund(Role::Support, 2001)), Decision::NeedsApproval);
    assert_eq!(log.decision(&ask_refund(Role::Manager, 2001)), Decision::Allowed);
    assert_eq!(log.decision(&ask_refund(Role::Warehouse, 1)), Decision::Refused);
    let mut exact = log.clone();
    exact.cmd(SUP, [refund_issued("F4", "R1", "O1", 2000, None), refund_posting(2000, 5000, 19)]);
    exact.assert_valid();
    let first = log.cmd(SUP, [refund_issued("F4", "R1", "O1", 2001, None), refund_posting(2001, 5000, 19)]);
    log.assert_one(Code::I6, first);
}

#[test]
fn exchanges_only_into_another_sku_of_the_family() {
    let log = shirts();
    for (sku, decision) in [
        ("shirt-l", Decision::Allowed),
        ("shirt-m", Decision::Refused),
        ("boot", Decision::Refused),
        ("?", Decision::Refused),
    ] {
        assert_eq!(log.decision(&ask_exchange(1, sku)), decision, "{sku}");
        let mut log = log.clone();
        log.cmd(SUP, [exchange_opened("R1", "O1", 1, sku, 1000)]);
        if decision == Decision::Allowed { log.assert_valid() } else { log.assert_one(Code::I6, None) }
    }
}

#[test]
fn support_acts_only_for_the_customer_of_an_open_ticket() {
    let mut log = shirts();
    log.without_ticket(|log| log.cmd(SUP, [return_opened("R1", "O1", 1, Reason::Defective, 1000, None)]));
    log.assert_one(Code::I6, None);
    let bob = || {
        let mut log = Log::new();
        log.delivered("O1", "ann", &[("shirt-m", 3, 1000)]);
        log.ticket("T1", "bob");
        log
    };
    let bodies = [
        Body::ToolRead { tool: "orders.get".into(), args: json!({"order": "O1"}) },
        Body::ApprovalRequested {
            approval: "A1".into(),
            command_sha256: "x".into(),
            tool: "returns.open".into(),
            order: "O1".into(),
            amount_cents: 1000,
        },
    ];
    for body in bodies {
        let mut log = bob();
        log.cmd(SUP, [body]);
        log.assert_one(Code::I6, None);
    }
    let mut manager = bob();
    manager.cmd(MAN, [return_opened("R1", "O1", 1, Reason::Defective, 1000, None)]);
    manager.assert_valid();
    let mut log = bob();
    log.add(CUSTOMER, Body::TicketOpened { ticket: "T2".into(), customer: "bob".into(), lang: "x".into() });
    log.cmd(SUP, [closed("T2")]);
    log.assert_one(Code::I6, None);
}

#[test]
fn order_totals_prices_and_vat_rates() {
    let new = |lines: &[(&str, i64, i64)], rate| order_placed("O1", "ann", lines, rate, Origin::New, None);
    let mut total = Log::new();
    total.add(CUSTOMER, new(&[("shirt-m", 1, 1000)], 19));
    total.edit(|e| {
        if let Body::OrderPlaced { total_cents, .. } = &mut e.body {
            *total_cents = 999;
        }
    });
    let mut price = Log::new();
    price.add(CUSTOMER, new(&[("shirt-m", 1, 999)], 19));
    let mut rate = Log::new();
    rate.add(CUSTOMER, new(&[("shirt-m", 1, 1000)], 24));
    let mut quantity = Log::new();
    quantity.add(CUSTOMER, new(&[("shirt-m", 1, 1000), ("sock", 0, 500)], 19));
    for log in [total, price, rate, quantity] {
        let found = log.audit();
        let codes: Vec<Code> = found.violations().iter().map(|v| v.code).collect();
        assert_eq!(codes, [Code::I6], "{:?}", found.violations());
    }
}

fn reorder(log: &mut Log, who: (&str, Role), customer: &str, line: (&str, i64, i64), old: &str) -> i64 {
    let rate = if customer == "ann" { 19 } else { 24 };
    let (total, id) = (line.1 * line.2, "O9");
    let v = vat(total, rate);
    log.cmd(
        who,
        [
            order_placed(id, customer, &[line], rate, Origin::Reorder, Some(old)),
            Body::PaymentCaptured { order: id.into(), amount_cents: total },
            posting(&[("cash", total, 0), ("sales", 0, total - v), ("vat", 0, v)]),
        ],
    )
}

#[test]
fn reorders() {
    let ask = |qty, line| Request::Reorder { role: Role::Support, order: "O1".into(), line, qty };
    let log = shirts();
    for (qty, line, decision) in [
        (1, 1, Decision::Allowed),
        (10, 1, Decision::Allowed),
        (11, 1, Decision::Refused),
        (0, 1, Decision::Refused),
        (1, 2, Decision::Refused),
    ] {
        assert_eq!(log.decision(&ask(qty, line)), decision);
    }
    let accounting = Request::Reorder { role: Role::Accounting, order: "O1".into(), line: 1, qty: 1 };
    assert_eq!(log.decision(&accounting), Decision::Refused);
    let mut scarce = shirts();
    scarce.without_ticket(|log| log.order("O2", "bob", &[("shirt-m", 12, 1000)]));
    assert_eq!(scarce.decision(&ask(5, 1)), Decision::Allowed);
    assert_eq!(scarce.decision(&ask(6, 1)), Decision::Refused);

    for (who, customer, line, old, code) in [
        (SUP, "ann", ("shirt-m", 11, 1000), "O1", Code::I6),
        (SUP, "ann", ("shirt-m", 1, 900), "O1", Code::I6),
        (SUP, "ann", ("sock", 1, 500), "O1", Code::I5),
        (SUP, "ann", ("shirt-m", 1, 1000), "?", Code::I5),
        (MAN, "bob", ("shirt-m", 1, 1000), "O1", Code::I6),
        (WH, "ann", ("shirt-m", 1, 1000), "O1", Code::I6),
    ] {
        let mut log = shirts();
        let first = reorder(&mut log, who, customer, line, old);
        log.assert_one(code, first);
    }
}

// I7

#[test]
fn a_key_is_one_block_with_one_main_event() {
    let mut log = Log::new();
    let shipped = |o: &str| Body::OrderShipped { order: o.into(), shipment: format!("s-{o}") };
    let post = || posting(&[("cogs", 400, 0), ("inventory", 0, 400)]);
    log.order("O1", "ann", &[("shirt-m", 1, 1000)]);
    log.order("O2", "ann", &[("shirt-m", 1, 1000)]);
    let mut two = log.clone();
    let first = two.cmd_key("k", WH, [shipped("O1"), post(), shipped("O2"), post()]);
    two.assert_one(Code::I7, first + 2);
    let mut broken = log.clone();
    broken.cmd_key("k", WH, [shipped("O1"), post()]);
    broken.add(WORLD, policy("P2", 1, &[], 1));
    let again = broken.cmd_key("k", WH, [shipped("O2"), post()]);
    broken.assert_one(Code::I7, again);
    let mut other = log.clone();
    other.cmd_key("k", WH, [shipped("O1"), post()]);
    other.edit(|e| e.command_sha256 = Some("another".into()));
    other.assert_one(Code::I7, None);
    // Its posting is not under the key of the command.
    log.cmd(WH, [shipped("O1"), post()]);
    log.edit(|e| (e.command_key, e.command_sha256) = (None, None));
    log.assert_one(Code::I7, None);
}

#[test]
fn a_refused_command_uses_its_key() {
    let mut log = Log::new();
    log.cmd_key("k", MAN, [refused("r1"), refused("r1")]);
    log.assert_one(Code::I7, None);
    let mut log = Log::new();
    log.cmd_key("k", MAN, [refused("r1")]);
    let mut reused = log.clone();
    let seq = reused.cmd_key("k", MAN, [refused("key-reuse")]);
    assert_eq!(reused.codes(), [(seq, Code::I8), (seq, Code::I7)]);
    // It has neither a key nor a digest (section 12).
    log.add(MAN, refused("key-reuse"));
    log.assert_valid();
    log.edit(|e| e.command_sha256 = Some("x".into()));
    log.assert_one(Code::I8, None);
}

// I8

#[test]
fn envelopes() {
    let changes: [fn(&mut bizlab_log::Event); 9] = [
        |e| e.seq += 1,
        |e| e.t = -1,
        |e| e.prev_sha256 = "00".into(),
        |e| e.data_origin = "real".into(),
        |e| e.cause = Some(e.seq),
        |e| e.command_key = None,
        |e| e.command_sha256 = None,
        |e| (e.command_key, e.command_sha256) = (None, None),
        |e| e.actor = "a\0b".into(),
    ];
    for (i, change) in changes.into_iter().enumerate() {
        let mut log = Log::new();
        log.cmd(MAN, [Body::ToolRead { tool: "stock.get".into(), args: json!({"sku": "boot"}) }]);
        let event = log.events.last_mut().unwrap();
        change(event);
        if let Ok(sha) = event.expected_sha256() {
            event.sha256 = sha;
        }
        let seq = event.seq;
        // The log goes on from the faulty event without further reports.
        let mut next = log.event(WORLD, policy("P2", 1, &[], 1));
        (next.seq, next.t) = (seq + 1, 0);
        next.sha256 = next.expected_sha256().unwrap();
        log.events.push(next);
        let codes = log.codes();
        assert!(codes.contains(&(seq, Code::I8)), "{i}: {codes:?}");
        assert!(i == 8 || codes.len() == 1, "{i}: {codes:?}");
    }
}

#[test]
fn a_changed_event_does_not_fit_its_digest() {
    let mut log = Log::new();
    if let Body::ProductAdded { price_cents, .. } = &mut log.events[3].body {
        *price_cents += 1;
    }
    log.assert_one(Code::I8, 4);
    let mut log = Log::new();
    log.events.remove(3);
    assert_eq!(log.codes()[..2], [(5, Code::I8), (5, Code::I8)]);
}

#[test]
fn ticket_events_carry_their_ticket_and_no_lease() {
    let mut log = Log::new();
    log.ticket("T1", "ann");
    log.assert_valid();
    log.edit(|e| e.lease = Some(1));
    log.assert_one(Code::I8, None);
    log.edit(|e| (e.lease, e.ticket) = (None, None));
    log.assert_one(Code::I8, None);
}

// I9

#[test]
fn only_the_newest_lease_counts() {
    let mut log = shirts();
    log.take_lease("T1", 2);
    log.cmd(SUP, [Body::ToolRead { tool: "orders.list".into(), args: json!({}) }]);
    log.assert_valid();
    for lease in [Some(1), Some(3), None] {
        let mut log = log.clone();
        log.lease = lease;
        log.cmd(SUP, [refused("stale-lease")]);
        log.assert_valid();
        // One report for the whole command.
        let first = reorder(&mut log, SUP, "ann", ("shirt-m", 1, 1000), "O1");
        log.assert_one(Code::I9, first);
    }
}

#[test]
fn returns_that_are_not_what_they_say() {
    let mut log = shirts();
    log.cmd(SUP, [return_opened("R1", "O1", 1, Reason::Defective, 1000, None)]);
    log.edit(|e| {
        if let Body::ReturnOpened { new_sku, purpose, .. } = &mut e.body {
            assert_eq!(*purpose, Purpose::Refund);
            *new_sku = Some("shirt-l".into());
        }
    });
    log.assert_one(Code::I5, None);
}
