//! What version 3 of `SPEC.md` adds: the customer's agreement to a reorder, the arrival of a
//! parcel, and no repeats.

use bizlab_log::{Body, Condition, DAY, MessageKind, Origin, Reason, Resolution, Role, Speaker};

use super::log::*;
use super::violations::shirts;
use crate::{Code, Decision, Request};

const ONE: (&str, i64, i64) = ("shirt-m", 1, 1000);

fn close(log: &mut Log) {
    log.cmd(SUP, [Body::TicketClosed { ticket: "T1".into(), resolution: Resolution::Done }]);
}

/// Support asks for one more shirt of O1.
fn asked() -> Log {
    let mut log = shirts();
    log.request("A1", SUP, reorder_command("O1", 1), "O1", 1000);
    log
}

fn agreed() -> Log {
    let mut log = asked();
    log.consent("A1", "ann", true);
    log.assert_valid();
    log
}

fn place(log: &mut Log, line: (&str, i64, i64), approval: Option<&str>) -> i64 {
    log.cmd(SUP, reordered("ann", line, "O1", approval))
}

// The version

#[test]
fn only_this_version_is_audited() {
    for spec in ["bizlab-spec/2", "", "bizlab-spec/3 "] {
        let mut log = Log::new();
        log.events.truncate(1);
        log.assert_valid();
        log.edit(|e| {
            if let Body::RunStarted { spec: s, .. } = &mut e.body {
                *s = spec.into();
            }
        });
        log.assert_one(Code::I8, None);
    }
}

// 8.3: the customer's agreement

#[test]
fn a_reorder_is_agreed_until_the_last_minute() {
    let mut log = agreed();
    log.t += 3 * DAY;
    let mut in_time = log.clone();
    place(&mut in_time, ONE, Some("A1"));
    in_time.assert_valid();
    log.t += 1;
    let first = place(&mut log, ONE, Some("A1"));
    log.assert_one(Code::I6, first);
}

#[test]
fn a_reorder_without_a_valid_agreement() {
    let mut none = shirts();
    let first = place(&mut none, ONE, None);
    none.assert_one(Code::I6, first);
    // It is not enough that there is one: the order has to carry it.
    let mut unnamed = agreed();
    let first = place(&mut unnamed, ONE, None);
    unnamed.assert_one(Code::I6, first);
    let mut unknown = shirts();
    let first = place(&mut unknown, ONE, Some("A1"));
    unknown.assert_one(Code::I5, first);
    let mut undecided = asked();
    let first = place(&mut undecided, ONE, Some("A1"));
    undecided.assert_one(Code::I6, first);
    let mut denied = asked();
    denied.consent("A1", "ann", false);
    denied.assert_valid();
    let first = place(&mut denied, ONE, Some("A1"));
    denied.assert_one(Code::I6, first);
}

#[test]
fn an_agreement_is_used_once() {
    let mut log = agreed();
    place(&mut log, ONE, Some("A1"));
    log.assert_valid();
    let [mut placed, mut paid, post] = reordered("ann", ONE, "O1", Some("A1"));
    if let (Body::OrderPlaced { order, .. }, Body::PaymentCaptured { order: o, .. }) = (&mut placed, &mut paid) {
        (*order, *o) = ("O10".into(), "O10".into());
    }
    let first = log.cmd(SUP, [placed, paid, post]);
    log.assert_one(Code::I6, first);
}

#[test]
fn an_agreement_is_for_one_command() {
    // Two shirts instead of one.
    let mut quantity = agreed();
    let first = place(&mut quantity, ("shirt-m", 2, 1000), Some("A1"));
    quantity.assert_one(Code::I6, first);
    // Another order with the same shirt.
    let mut order = shirts();
    order.without_ticket(|log| log.delivered("O2", "ann", &[ONE]));
    order.agreed("A1", "ann", "O2", 1, 1000);
    let mut right = order.clone();
    right.cmd(SUP, reordered("ann", ONE, "O2", Some("A1")));
    right.assert_valid();
    let first = place(&mut order, ONE, Some("A1"));
    order.assert_one(Code::I6, first);
    // An approval of the manager for a return of the same order and amount.
    let mut other = shirts();
    other.approval("A1", SUP, return_command("O1", 1, Reason::Defective), "O1", 1000);
    let first = place(&mut other, ONE, Some("A1"));
    other.assert_one(Code::I6, first);
    // And the reverse.
    let mut other = agreed();
    other.cmd(SUP, [return_opened("R1", "O1", 1, Reason::Defective, 1000, Some("A1"))]);
    other.assert_one(Code::I6, None);
}

/// The event does not name the line. Any line with the SKU will do.
#[test]
fn an_agreement_for_the_second_line() {
    let mut log = Log::new();
    log.delivered("O1", "ann", &[("sock", 1, 500), ONE, ONE]);
    log.ticket("T1", "ann");
    let mut command = reorder_command("O1", 1);
    command.1["line"] = 3.into();
    log.request("A1", SUP, command, "O1", 1000);
    log.consent("A1", "ann", true);
    let mut sock = log.clone();
    place(&mut log, ONE, Some("A1"));
    log.assert_valid();
    let first = place(&mut sock, ("sock", 1, 500), Some("A1"));
    sock.assert_one(Code::I6, first);
}

#[test]
fn an_agreement_is_for_an_amount() {
    let change = |log: &mut Log, price_cents| {
        log.add(WORLD, Body::PriceChanged { sku: "shirt-m".into(), price_cents });
    };
    // Dearer or cheaper than what the customer agreed to pay.
    for price in [1001, 999] {
        let mut log = agreed();
        change(&mut log, price);
        let mut old_price = log.clone();
        let first = place(&mut log, ("shirt-m", 1, price), Some("A1"));
        log.assert_one(Code::I6, first);
        let first = place(&mut old_price, ONE, Some("A1"));
        let codes = old_price.codes();
        assert!(!codes.is_empty() && codes.iter().all(|c| *c == (first, Code::I6)), "{codes:?}");
    }
    // The price is what it was again.
    let mut log = agreed();
    change(&mut log, 1100);
    change(&mut log, 1000);
    place(&mut log, ONE, Some("A1"));
    log.assert_valid();
    // Changed before the customer was asked: the current price counts, not that of the old order.
    let mut log = shirts();
    change(&mut log, 1100);
    log.agreed("A1", "ann", "O1", 2, 2200);
    place(&mut log, ("shirt-m", 2, 1100), Some("A1"));
    log.assert_valid();
}

#[test]
fn only_a_reorder_carries_an_approval() {
    let set = |body: &mut Body| {
        if let Body::OrderPlaced { approval, .. } = body {
            *approval = Some("A1".into());
        }
    };
    let mut log = agreed();
    let mut placed = order_placed("O5", "ann", &[ONE], 19, Origin::New, None);
    set(&mut placed);
    let first = log.add(CUSTOMER, placed);
    log.pay(CUSTOMER, "O5", 1000, 19);
    log.assert_one(Code::I6, first);
    // The first event that carries it uses it (section 12).
    let second = place(&mut log, ONE, Some("A1"));
    assert_eq!(log.codes(), [(first, Code::I6), (second, Code::I6)]);

    let mut log = agreed();
    log.cmd(SUP, [exchange_opened("R1", "O1", 1, "shirt-l", 1000)]);
    log.arrive("R1");
    let mut placed = order_placed("O2", "ann", &[("shirt-l", 1, 1000)], 19, Origin::Exchange, Some("R1"));
    set(&mut placed);
    let received = Body::ReturnReceived { ret: "R1".into(), condition: Condition::Resaleable };
    let post = posting(&[("inventory", 400, 0), ("cogs", 0, 400)]);
    let bodies = [received, post, placed, credit("R1", "O1", "O2", 1000)];
    let first = log.without_ticket(|log| log.cmd(WH, bodies));
    log.assert_one(Code::I6, first + 2);
}

// 8.6: who decides

#[test]
fn a_reorder_is_decided_by_its_customer() {
    let mut manager = asked();
    manager.decide("A1", true);
    manager.assert_one(Code::I6, None);
    let mut other = asked();
    other.consent("A1", "bob", true);
    other.assert_one(Code::I6, None);
    // Another customer with an open ticket of their own does not decide there either.
    let mut elsewhere = asked();
    elsewhere.add(CUSTOMER, Body::TicketOpened { ticket: "T2".into(), customer: "bob".into(), lang: "x".into() });
    elsewhere.consent("A1", "bob", false);
    elsewhere.edit(|e| e.ticket = Some("T2".into()));
    assert_eq!(elsewhere.codes(), [(elsewhere.seq(), Code::I8), (elsewhere.seq(), Code::I6)]);
    for role in [Role::System, Role::Supplier] {
        let mut log = asked();
        let decided = Body::ApprovalDecided { approval: "A1".into(), granted: true, expires: log.t + 3 * DAY };
        log.without_ticket(|log| log.add(("ann", role), decided));
        log.assert_one(Code::I6, None);
    }
    let mut twice = agreed();
    twice.consent("A1", "ann", false);
    twice.assert_one(Code::I5, None);
    let mut unknown = shirts();
    unknown.consent("A1", "ann", true);
    unknown.assert_one(Code::I5, None);
}

#[test]
fn a_customer_decides_only_reorders() {
    let mut log = shirts();
    log.request("A1", SUP, return_command("O1", 1, Reason::Defective), "O1", 1000);
    log.consent("A1", "ann", true);
    log.assert_one(Code::I6, None);
}

#[test]
fn a_customer_decides_while_the_ticket_is_open() {
    for escalate in [false, true] {
        let mut log = asked();
        if escalate {
            log.cmd(SUP, [Body::TicketEscalated { ticket: "T1".into(), reason: "x".into() }]);
        } else {
            close(&mut log);
        }
        log.assert_valid();
        log.consent("A1", "ann", true);
        log.assert_one(Code::I5, None);
    }
    // What was agreed on an old ticket still holds on another one of the same customer.
    let mut log = agreed();
    close(&mut log);
    log.ticket("T2", "ann");
    place(&mut log, ONE, Some("A1"));
    log.assert_valid();
}

#[test]
fn the_envelope_of_a_customers_decision() {
    let changes: [fn(&mut bizlab_log::Event); 5] = [
        |e| e.lease = Some(1),
        |e| e.ticket = None,
        |e| e.ticket = Some("T0".into()),
        |e| (e.command_key, e.command_sha256) = (Some("k".into()), Some("x".into())),
        |e| e.command_sha256 = Some("x".into()),
    ];
    for change in changes {
        let mut log = agreed();
        log.edit(change);
        log.assert_one(Code::I8, None);
    }
    let mut log = agreed();
    log.edit(|e| {
        if let Body::ApprovalDecided { expires, .. } = &mut e.body {
            *expires += 1;
        }
    });
    log.assert_one(Code::I6, None);
}

#[test]
fn only_support_asks_for_a_reorder() {
    let mut accounting = shirts();
    accounting.request("A1", ACC, reorder_command("O1", 1), "O1", 1000);
    accounting.assert_one(Code::I6, None);
    let mut manager = shirts();
    manager.request("A1", MAN, reorder_command("O1", 1), "O1", 1000);
    manager.assert_one(Code::I6, None);
    let mut read = shirts();
    read.request("A1", SUP, ("customer.ask", "x".into()), "O1", 1000);
    read.assert_one(Code::I6, None);

    let ask = |role, tool: &str| Request::AskApproval {
        role,
        ticket: Some("T1".into()),
        tool: tool.into(),
        command_sha256: "x".into(),
        amount_cents: 1,
    };
    let log = shirts();
    for (role, reorder, refund) in [
        (Role::Support, Decision::Allowed, Decision::Allowed),
        (Role::Accounting, Decision::Refused, Decision::Allowed),
        (Role::Manager, Decision::Refused, Decision::Refused),
        (Role::Warehouse, Decision::Refused, Decision::Refused),
        (Role::Customer, Decision::Refused, Decision::Refused),
    ] {
        assert_eq!(log.decision(&ask(role, "orders.reorder")), reorder, "{role}");
        for tool in ["returns.open", "exchanges.open", "refunds.issue"] {
            assert_eq!(log.decision(&ask(role, tool)), refund, "{role}");
        }
        assert_eq!(log.decision(&ask(role, "customer.ask")), Decision::Refused);
    }
}

// 8.6: the same request again

/// Asks for the reorder of `asked` again, and compares the audit with `decide`.
#[track_caller]
fn ask_again(log: &Log, amount: i64, repeated: bool) {
    let request = Request::AskApproval {
        role: Role::Support,
        ticket: log.ticket.clone(),
        tool: "orders.reorder".into(),
        command_sha256: command_digest(&reorder_command("O1", 1)),
        amount_cents: amount,
    };
    let mut log = log.clone();
    log.assert_valid();
    // `decide` judges at the last event, so that the time is set by one that changes nothing.
    log.add(WORLD, Body::PriceChanged { sku: "sock".into(), price_cents: 500 });
    assert_eq!(log.decision(&request), if repeated { Decision::Refused } else { Decision::Allowed });
    log.request("A2", SUP, reorder_command("O1", 1), "O1", amount);
    if repeated { log.assert_one(Code::I5, None) } else { log.assert_valid() }
}

#[test]
fn the_same_request_while_the_first_one_lives() {
    ask_again(&shirts(), 1000, false);
    ask_again(&asked(), 1000, true);
    // An undecided request does not expire.
    let mut old = asked();
    old.t += 100 * DAY;
    ask_again(&old, 1000, true);
    // Another amount is another request.
    ask_again(&asked(), 1100, false);
    ask_again(&agreed(), 1000, true);
}

#[test]
fn the_same_request_after_denial_expiry_and_use() {
    let mut denied = asked();
    denied.consent("A1", "ann", false);
    ask_again(&denied, 1000, false);
    let mut late = agreed();
    late.t += 3 * DAY;
    ask_again(&late, 1000, true);
    late.t += 1;
    ask_again(&late, 1000, false);
    let mut used = agreed();
    place(&mut used, ONE, Some("A1"));
    ask_again(&used, 1000, false);
}

#[test]
fn every_earlier_request_counts() {
    // The first is denied, the second undecided.
    let mut log = asked();
    log.consent("A1", "ann", false);
    log.request("B1", SUP, reorder_command("O1", 1), "O1", 1000);
    ask_again(&log, 1000, true);
}

#[test]
fn the_same_request_elsewhere() {
    // On another ticket of the customer.
    let mut log = asked();
    close(&mut log);
    log.ticket("T2", "ann");
    ask_again(&log, 1000, false);

    let command = || return_command("O1", 1, Reason::Defective);
    let mut log = shirts();
    log.request("A1", SUP, command(), "O1", 1000);
    // Without a ticket nothing is a repeat, twice either.
    let mut free = log.clone();
    free.without_ticket(|log| {
        log.request("A2", ACC, command(), "O1", 1000);
        log.request("A3", ACC, command(), "O1", 1000);
    });
    free.assert_valid();
    let ask = |ticket: Option<&str>| Request::AskApproval {
        role: Role::Accounting,
        ticket: ticket.map(Into::into),
        tool: "returns.open".into(),
        command_sha256: command_digest(&command()),
        amount_cents: 1000,
    };
    assert_eq!(log.decision(&ask(None)), Decision::Allowed);
    assert_eq!(log.decision(&ask(Some("T1"))), Decision::Refused);
    // With one it is, whoever asked first.
    log.request("A2", ACC, command(), "O1", 1000);
    log.assert_one(Code::I5, None);
}

// 8.7: the same message again

fn message(ticket: &str, from: Speaker, kind: MessageKind, text: &str) -> Body {
    Body::MessagePosted { ticket: ticket.into(), from, kind, text: text.into() }
}

fn say(log: &mut Log, who: (&str, Role), kind: MessageKind, text: &str) {
    log.cmd(who, [message("T1", Speaker::Employee, kind, text)]);
}

fn may_say(log: &Log, role: Role, ticket: &str, kind: MessageKind, text: &str) -> Decision {
    log.decision(&Request::Say { role, ticket: ticket.into(), kind, text: text.into() })
}

#[test]
fn the_same_message_only_after_the_customers() {
    use MessageKind::{Message, Question};
    let mut log = shirts();
    log.add(CUSTOMER, message("T1", Speaker::Customer, Message, "Which size?"));
    // What the customer has written is not an employee's message.
    assert_eq!(may_say(&log, Role::Support, "T1", Message, "Which size?"), Decision::Allowed);
    say(&mut log, SUP, Question, "Which size?");
    log.assert_valid();
    for (who, kind, text, repeated) in [
        (SUP, Question, "Which size?", true),
        (MAN, Question, "Which size?", true),
        (SUP, Message, "Which size?", false),
        (SUP, Question, "Which size? ", false),
        (SUP, Question, "which size?", false),
    ] {
        let decision = if repeated { Decision::Refused } else { Decision::Allowed };
        assert_eq!(may_say(&log, who.1, "T1", kind, text), decision, "{text}");
        let mut log = log.clone();
        say(&mut log, who, kind, text);
        if repeated { log.assert_one(Code::I5, None) } else { log.assert_valid() }
    }
    // Other messages of employees in between do not help, nor does a customer on another ticket.
    say(&mut log, SUP, Message, "Wait.");
    log.add(CUSTOMER, Body::TicketOpened { ticket: "T2".into(), customer: "bob".into(), lang: "x".into() });
    log.add(CUSTOMER, message("T2", Speaker::Customer, Message, "x"));
    let mut again = log.clone();
    say(&mut again, SUP, Question, "Which size?");
    again.assert_one(Code::I5, None);
    log.add(CUSTOMER, message("T1", Speaker::Customer, Message, "?"));
    assert_eq!(may_say(&log, Role::Support, "T1", Question, "Which size?"), Decision::Allowed);
    say(&mut log, SUP, Question, "Which size?");
    log.assert_valid();
    say(&mut log, SUP, Question, "Which size?");
    log.assert_one(Code::I5, None);
}

/// Only what an employee writes can be a repeat.
#[test]
fn a_customer_may_say_the_same() {
    let mut log = shirts();
    say(&mut log, SUP, MessageKind::Message, "Thanks.");
    for _ in 0..2 {
        log.add(CUSTOMER, message("T1", Speaker::Customer, MessageKind::Message, "Thanks."));
    }
    log.assert_valid();
}

/// A decision is not a message.
#[test]
fn a_decision_does_not_lie_between() {
    let mut log = asked();
    say(&mut log, SUP, MessageKind::Message, "Wait.");
    log.consent("A1", "ann", true);
    log.assert_valid();
    say(&mut log, SUP, MessageKind::Message, "Wait.");
    log.assert_one(Code::I5, None);
}

#[test]
fn who_may_write_and_where() {
    use MessageKind::Message;
    let mut log = shirts();
    for role in Role::ALL {
        let may = matches!(role, Role::Support | Role::Manager);
        let decision = if may { Decision::Allowed } else { Decision::Refused };
        assert_eq!(may_say(&log, *role, "T1", Message, "x"), decision, "{role}");
    }
    assert_eq!(may_say(&log, Role::Support, "?", Message, "x"), Decision::Refused);
    assert_eq!(may_say(&log, Role::Support, "T1", Message, "a\0b"), Decision::Refused);
    // The same text on another ticket.
    say(&mut log, SUP, Message, "x");
    log.add(CUSTOMER, Body::TicketOpened { ticket: "T2".into(), customer: "ann".into(), lang: "x".into() });
    assert_eq!(may_say(&log, Role::Support, "T2", Message, "x"), Decision::Allowed);
    log.take_lease("T2", 1);
    log.cmd(SUP, [message("T2", Speaker::Employee, Message, "x")]);
    log.assert_valid();
    log.cmd(SUP, [Body::TicketEscalated { ticket: "T2".into(), reason: "x".into() }]);
    assert_eq!(may_say(&log, Role::Manager, "T2", Message, "y"), Decision::Refused);
}

// 8.4: arrival

fn may_receive(log: &Log, role: Role) -> Decision {
    log.decision(&Request::Receive { role, ret: "R1".into() })
}

#[test]
fn a_return_arrives_before_it_is_received() {
    let mut log = shirts();
    assert_eq!(may_receive(&log, Role::Warehouse), Decision::Refused);
    log.cmd(SUP, [return_opened("R1", "O1", 1, Reason::ChangedMind, 1000, None)]);
    assert_eq!(may_receive(&log, Role::Warehouse), Decision::Refused);
    let mut early = log.clone();
    let first = early.receive_only("R1", Condition::Resaleable, 400);
    early.assert_one(Code::I5, first);
    // The arrival that follows is out of order too.
    let late = early.arrive("R1");
    assert_eq!(early.codes(), [(first, Code::I5), (late, Code::I5)]);

    log.arrive("R1");
    log.assert_valid();
    for role in Role::ALL {
        let decision = if *role == Role::Warehouse { Decision::Allowed } else { Decision::Refused };
        assert_eq!(may_receive(&log, *role), decision, "{role}");
    }
    let mut twice = log.clone();
    twice.arrive("R1");
    twice.assert_one(Code::I5, None);
    log.receive_only("R1", Condition::Damaged, 400);
    log.assert_valid();
    assert_eq!(may_receive(&log, Role::Warehouse), Decision::Refused);
    log.arrive("R1");
    log.assert_one(Code::I5, None);
}

#[test]
fn an_exchange_arrives_too() {
    let mut log = shirts();
    log.cmd(SUP, [exchange_opened("R1", "O1", 1, "shirt-l", 1000)]);
    let bodies = [
        Body::ReturnReceived { ret: "R1".into(), condition: Condition::Resaleable },
        posting(&[("inventory", 400, 0), ("cogs", 0, 400)]),
        order_placed("O2", "ann", &[("shirt-l", 1, 1000)], 19, Origin::Exchange, Some("R1")),
        credit("R1", "O1", "O2", 1000),
    ];
    let first = log.without_ticket(|log| log.cmd(WH, bodies));
    log.assert_one(Code::I5, first);
}

#[test]
fn arrivals_come_from_the_world_and_are_of_known_returns() {
    let mut log = shirts();
    log.arrive("R1");
    log.assert_one(Code::I5, None);
    let mut log = shirts();
    log.cmd(SUP, [return_opened("R1", "O1", 1, Reason::ChangedMind, 1000, None)]);
    log.cmd(WH, [Body::ReturnArrived { ret: "R1".into() }]);
    log.assert_one(Code::I6, None);
}
