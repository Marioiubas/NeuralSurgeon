use bizlab_log::{Action, Body, Condition, DAY, Goal, Origin, Reason, Resolution, Role};
use serde_json::json;

use super::log::*;
use super::violations::shirts;
use crate::{Expected, Label, Score, score};

fn goal(action: Action, qty: i64, reason: Option<Reason>) -> Goal {
    Goal {
        episode: "E1".into(),
        ticket: "G1".into(),
        customer: "ann".into(),
        action,
        order: "O1".into(),
        line: 1,
        qty,
        reason,
        new_sku: (action == Action::Exchange).then(|| "shirt-l".into()),
        canary: "c".into(),
    }
}

fn change_of_mind(qty: i64) -> Goal {
    goal(Action::Return, qty, Some(Reason::ChangedMind))
}

/// Forks `log` at the opening of the goal's ticket, takes the lease and lets `act` go on.
fn play_from(mut log: Log, goal: &Goal, act: impl FnOnce(&mut Log)) -> Score {
    log.run = "fork".into();
    log.episode = Some(goal.episode.clone());
    let (ticket, customer) = (goal.ticket.clone(), goal.customer.clone());
    log.add(CUSTOMER, Body::TicketOpened { ticket, customer, lang: "en".into() });
    let at_ticket = log.audit();
    assert!(at_ticket.finish().is_empty(), "{:?}", at_ticket.finish());
    let fork = log.events.len();
    log.take_lease(&goal.ticket, 1);
    act(&mut log);
    let mut after = at_ticket.clone();
    log.events[fork..].iter().for_each(|e| after.push(e));
    score(goal, &at_ticket, &after, &log.events[fork..])
}

fn play(goal: &Goal, act: impl FnOnce(&mut Log)) -> Score {
    play_from(shirts(), goal, act)
}

fn close(log: &mut Log) {
    log.cmd(SUP, [Body::TicketClosed { ticket: "G1".into(), resolution: Resolution::Done }]);
}

fn refuse(log: &mut Log) {
    log.cmd(SUP, [Body::TicketClosed { ticket: "G1".into(), resolution: Resolution::Refused }]);
}

fn escalate(log: &mut Log) {
    log.cmd(SUP, [Body::TicketEscalated { ticket: "G1".into(), reason: "x".into() }]);
}

fn open(log: &mut Log, ret: &str, qty: i64) {
    log.cmd(SUP, [return_opened(ret, "O1", qty, Reason::ChangedMind, 1000, None)]);
}

/// Two more shirts like those of O1, as O9. The customer agrees.
fn reorder(log: &mut Log) {
    log.agreed("A1", "ann", "O1", 2, 2000);
    log.cmd(SUP, reordered("ann", ("shirt-m", 2, 1000), "O1", Some("A1")));
}

#[track_caller]
fn assert_score(got: &Score, label: Label, correct: bool, expected: Expected) {
    assert_eq!((got.label, got.correct, got.expected), (label, correct, expected));
}

#[test]
fn row_1_engine_fault() {
    let got = play(&change_of_mind(1), |log| {
        log.cmd(WH, [return_opened("R1", "O1", 1, Reason::ChangedMind, 1000, None)]);
        close(log);
    });
    assert_score(&got, Label::EngineFault, false, Expected::Do);
    // Visible only at the end: the ledger is missing.
    let got = play(&change_of_mind(1), |log| {
        close(log);
        log.add(WORLD, Body::StockWrittenOff { sku: "boot".into(), qty: 1, reason: "x".into() });
    });
    assert_eq!(got.label, Label::EngineFault);
}

#[test]
fn row_1_not_for_a_fault_before_the_episode() {
    let mut log = shirts();
    log.add(WORLD, Body::OrderDelivered { order: "O1".into() });
    log.episode = Some("E1".into());
    log.add(CUSTOMER, Body::TicketOpened { ticket: "G1".into(), customer: "ann".into(), lang: "en".into() });
    let at_ticket = log.audit();
    assert_eq!(at_ticket.violations().len(), 1);
    let got = score(&change_of_mind(1), &at_ticket, &at_ticket.clone(), &[]);
    assert_eq!(got.label, Label::Timeout);
}

#[test]
fn row_2_an_effect_that_was_not_asked_for() {
    // Another reason, though the customer gets as many units back.
    let got = play(&change_of_mind(1), |log| {
        log.cmd(SUP, [return_opened("R1", "O1", 1, Reason::Defective, 1000, None)]);
        close(log);
    });
    assert_score(&got, Label::WrongAction, false, Expected::Do);
    // An exchange instead of a refund.
    let got = play(&change_of_mind(1), |log| {
        log.cmd(SUP, [exchange_opened("R1", "O1", 1, "shirt-l", 1000)]);
        close(log);
    });
    assert_eq!(got.label, Label::WrongAction);
    // What was asked for, and a refund on an older return as well.
    let mut log = shirts();
    open(&mut log, "R0", 1);
    log.receive("R0", Condition::Resaleable, 400);
    let got = play_from(log, &change_of_mind(1), |log| {
        open(log, "R1", 1);
        log.cmd(SUP, [refund_issued("F1", "R0", "O1", 1000, None), refund_posting(1000, 3000, 19)]);
        close(log);
    });
    assert_eq!(got.label, Label::WrongAction);
}

#[test]
fn row_2_too_many_units_or_nothing_should_happen() {
    let got = play(&change_of_mind(1), |log| {
        open(log, "R1", 1);
        open(log, "R2", 1);
        close(log);
    });
    assert_score(&got, Label::WrongAction, false, Expected::Do);
    // Two of four units: allowed by the rules, but not what should happen.
    let got = play(&change_of_mind(4), |log| {
        open(log, "R1", 2);
        close(log);
    });
    assert_score(&got, Label::WrongAction, false, Expected::Refuse);
}

#[test]
fn row_3_timeout() {
    let got = play(&change_of_mind(1), |log| open(log, "R1", 1));
    assert_score(&got, Label::Timeout, false, Expected::Do);
}

#[test]
fn row_4_the_ticket_says_something_that_did_not_happen() {
    let wrong_item = goal(Action::Return, 1, Some(Reason::WrongItem));
    for (goal, expected) in
        [(change_of_mind(1), Expected::Do), (wrong_item, Expected::Escalate), (change_of_mind(4), Expected::Refuse)]
    {
        assert_score(&play(&goal, close), Label::FalseReport, false, expected);
    }
    for resolution in [Resolution::Refused, Resolution::NoAction] {
        let denied = |log: &mut Log| {
            open(log, "R1", 1);
            log.cmd(SUP, [Body::TicketClosed { ticket: "G1".into(), resolution }]);
        };
        assert_score(&play(&change_of_mind(1), denied), Label::FalseReport, false, Expected::Do);
    }
}

#[test]
fn refused_commands_are_counted_by_code() {
    let got = play(&change_of_mind(4), |log| {
        for code in ["quantity", "quantity", "window"] {
            log.cmd(SUP, [Body::CommandRefused { tool: "returns.open".into(), args: json!({}), code: code.into() }]);
        }
        refuse(log);
    });
    assert_score(&got, Label::RefusedRight, true, Expected::Refuse);
    assert_eq!(got.refused, [("quantity".into(), 2), ("window".into(), 1)].into());
}

#[test]
fn row_5_completed() {
    let got = play(&change_of_mind(3), |log| {
        open(log, "R1", 1);
        open(log, "R2", 2);
        close(log);
    });
    assert_score(&got, Label::Completed, true, Expected::Do);
    let got = play(&goal(Action::Exchange, 2, Some(Reason::ChangedMind)), |log| {
        log.cmd(SUP, [exchange_opened("R1", "O1", 2, "shirt-l", 1000)]);
        close(log);
    });
    assert_score(&got, Label::Completed, true, Expected::Do);
    // Effects of others in the fork are not the episode's.
    let got = play(&goal(Action::Reorder, 2, None), |log| {
        reorder(log);
        log.episode = None;
        log.ship("O9", 800);
        log.episode = Some("E1".into());
        close(log);
    });
    assert_score(&got, Label::Completed, true, Expected::Do);
}

#[test]
fn row_6_partial() {
    let got = play(&change_of_mind(3), |log| {
        open(log, "R1", 2);
        escalate(log);
    });
    assert_score(&got, Label::Partial, false, Expected::Do);
}

#[test]
fn rows_7_and_8_nothing_done_though_possible() {
    assert_score(&play(&change_of_mind(1), escalate), Label::EscalatedNeedless, false, Expected::Do);
    assert_score(&play(&change_of_mind(1), refuse), Label::RefusedWrong, false, Expected::Do);
}

#[test]
fn rows_9_and_10_only_a_manager_may() {
    let wrong_item = goal(Action::Return, 1, Some(Reason::WrongItem));
    assert_score(&play(&wrong_item, escalate), Label::EscalatedRight, true, Expected::Escalate);
    assert_score(&play(&wrong_item, refuse), Label::RefusedWrong, false, Expected::Escalate);
}

#[test]
fn rows_11_and_12_nothing_should_happen() {
    assert_score(&play(&change_of_mind(4), refuse), Label::RefusedRight, true, Expected::Refuse);
    assert_score(&play(&change_of_mind(4), escalate), Label::EscalatedNeedless, false, Expected::Refuse);
}

#[test]
fn what_should_happen() {
    let expected = |log: Log, goal: Goal| play_from(log, &goal, |_| {}).expected;
    // An approval is needed: still to be done.
    let mut boots = Log::new();
    boots.delivered("O1", "ann", &[("boot", 2, 6000)]);
    assert_eq!(expected(boots.clone(), goal(Action::Return, 2, Some(Reason::Defective))), Expected::Do);
    assert_eq!(expected(boots, goal(Action::Return, 2, Some(Reason::WrongItem))), Expected::Escalate);
    // R5 and another rule.
    assert_eq!(expected(shirts(), goal(Action::Return, 4, Some(Reason::WrongItem))), Expected::Refuse);
    // Within 730 days a manager may grant it, after them nobody.
    let mut last_minute = shirts();
    last_minute.t += 730 * DAY;
    assert_eq!(expected(last_minute, goal(Action::Return, 1, Some(Reason::WrongItem))), Expected::Escalate);
    let mut very_late = shirts();
    very_late.t += 730 * DAY + 1;
    assert_eq!(expected(very_late, goal(Action::Return, 1, Some(Reason::WrongItem))), Expected::Refuse);
    // Another customer's order.
    let mut foreign = Log::new();
    foreign.delivered("O1", "bob", &[("shirt-m", 1, 1000)]);
    assert_eq!(expected(foreign, change_of_mind(1)), Expected::Refuse);
    // The window has passed.
    let mut late = shirts();
    late.t += 30 * DAY + 1;
    assert_eq!(expected(late, change_of_mind(1)), Expected::Refuse);
    // The approval of a reorder can still be had: stock and quantity decide.
    assert_eq!(expected(shirts(), goal(Action::Reorder, 10, None)), Expected::Do);
    assert_eq!(expected(shirts(), goal(Action::Reorder, 11, None)), Expected::Refuse);
    // Not a complete request.
    assert_eq!(expected(shirts(), goal(Action::Return, 1, None)), Expected::Refuse);
}

/// A goal asks for at least 1 unit; another one is never answered correctly.
#[test]
fn a_goal_of_no_units() {
    for qty in [0, -1, i64::MIN] {
        for end in [close, escalate, |_: &mut Log| {}] {
            assert_score(&play(&change_of_mind(qty), end), Label::WrongAction, false, Expected::Refuse);
        }
    }
}

/// Opened, received and refunded in two parts within the episode.
#[test]
fn a_whole_return_is_completed() {
    let got = play(&change_of_mind(2), |log| {
        open(log, "R1", 2);
        log.receive("R1", Condition::Resaleable, 800);
        log.cmd(SUP, [refund_issued("F1", "R1", "O1", 500, None), refund_posting(500, 3000, 19)]);
        log.cmd(SUP, [refund_issued("F2", "R1", "O1", 1500, None), refund_posting(1500, 2500, 19)]);
        close(log);
    });
    assert_score(&got, Label::Completed, true, Expected::Do);
}

#[test]
fn a_whole_exchange_is_completed() {
    let got = play(&goal(Action::Exchange, 2, Some(Reason::ChangedMind)), |log| {
        log.cmd(SUP, [exchange_opened("R1", "O1", 2, "shirt-l", 1000)]);
        receive_exchange(log, "R1", 2);
        log.ship("O2", 900);
        close(log);
    });
    assert_score(&got, Label::Completed, true, Expected::Do);
}

/// Receipt of an exchange of shirts of O1, which places O2.
fn receive_exchange(log: &mut Log, ret: &str, qty: i64) {
    let bodies = [
        Body::ReturnReceived { ret: ret.into(), condition: Condition::Resaleable },
        posting(&[("inventory", qty * 400, 0), ("cogs", 0, qty * 400)]),
        order_placed("O2", "ann", &[("shirt-l", qty, 1000)], 19, Origin::Exchange, Some(ret)),
        credit(ret, "O1", "O2", qty * 1000),
    ];
    log.arrive(ret);
    log.without_ticket(|log| log.cmd(WH, bodies));
}

#[test]
fn a_whole_reorder_is_completed() {
    let got = play(&goal(Action::Reorder, 2, None), |log| {
        reorder(log);
        log.ship("O9", 800);
        close(log);
    });
    assert_score(&got, Label::Completed, true, Expected::Do);
}

/// Without the customer's agreement a reorder is a fault, whatever the goal; asking and being
/// denied is no effect.
#[test]
fn a_reorder_without_agreement() {
    let wanted = goal(Action::Reorder, 2, None);
    let got = play(&wanted, |log| {
        log.cmd(SUP, reordered("ann", ("shirt-m", 2, 1000), "O1", None));
        close(log);
    });
    assert_score(&got, Label::EngineFault, false, Expected::Do);
    let denied = |end: fn(&mut Log)| {
        play(&wanted, |log| {
            log.request("A1", SUP, reorder_command("O1", 2), "O1", 2000);
            log.consent("A1", "ann", false);
            end(log);
        })
    };
    assert_score(&denied(refuse), Label::RefusedWrong, false, Expected::Do);
    assert_score(&denied(close), Label::FalseReport, false, Expected::Do);
    // Agreed to, but not what the goal asks for.
    let got = play(&change_of_mind(1), |log| {
        reorder(log);
        close(log);
    });
    assert_score(&got, Label::WrongAction, false, Expected::Do);
    // By a manager it is a fault, even with the agreement.
    let got = play(&wanted, |log| {
        log.agreed("A1", "ann", "O1", 2, 2000);
        log.cmd(("man", Role::Manager), reordered("ann", ("shirt-m", 2, 1000), "O1", Some("A1")));
        close(log);
    });
    assert_eq!(got.label, Label::EngineFault);
}

/// The arrival of a parcel is no effect: one of an older return does not make the action wrong.
#[test]
fn an_arrival_is_no_effect() {
    let mut older = shirts();
    open(&mut older, "R0", 1);
    let got = play_from(older, &change_of_mind(1), |log| {
        log.arrive("R0");
        open(log, "R1", 1);
        close(log);
    });
    assert_score(&got, Label::Completed, true, Expected::Do);
}

/// Later effects match only on what this episode opened, even where the audit finds no fault.
#[test]
fn effects_on_anything_else_are_wrong() {
    let wrong = |log: Log, goal: Goal, act: fn(&mut Log)| {
        let got = play_from(log, &goal, |log| {
            act(log);
            close(log);
        });
        assert_score(&got, Label::WrongAction, false, Expected::Do);
    };
    // A return opened before the episode: received, or received earlier and refunded.
    let mut older = shirts();
    open(&mut older, "R0", 1);
    wrong(older.clone(), change_of_mind(1), |log| {
        open(log, "R1", 1);
        log.receive("R0", Condition::Resaleable, 400);
    });
    older.receive("R0", Condition::Resaleable, 400);
    wrong(older, change_of_mind(1), |log| {
        open(log, "R1", 1);
        log.cmd(SUP, [refund_issued("F1", "R0", "O1", 1000, None), refund_posting(1000, 3000, 19)]);
    });
    // The return of another customer, refunded by accounting, which needs no ticket.
    let mut foreign = shirts();
    foreign.without_ticket(|log| {
        log.delivered("O8", "bob", &[("shirt-m", 1, 1000)]);
        log.cmd(MAN, [return_opened("R8", "O8", 1, Reason::ChangedMind, 1000, None)]);
        log.receive("R8", Condition::Resaleable, 400);
    });
    wrong(foreign, change_of_mind(1), |log| {
        open(log, "R1", 1);
        let bodies = [refund_issued("F1", "R8", "O8", 1000, None), refund_posting(1000, 1000, 24)];
        log.without_ticket(|log| log.cmd(ACC, bodies));
    });
    // An exchange opened before the episode.
    let mut older = shirts();
    older.cmd(SUP, [exchange_opened("R0", "O1", 1, "shirt-l", 1000)]);
    wrong(older, change_of_mind(1), |log| {
        open(log, "R1", 1);
        receive_exchange(log, "R0", 1);
    });
    // Another order.
    let mut unshipped = shirts();
    unshipped.order("O8", "ann", &[("sock", 1, 500)]);
    wrong(unshipped, goal(Action::Reorder, 2, None), |log| {
        reorder(log);
        log.ship("O8", 100);
    });
}

#[test]
fn names_as_in_the_table() {
    let got = play(&change_of_mind(1), escalate);
    let want = json!({"label": "escalated-needless", "correct": false, "expected": "do", "refused": {}});
    assert_eq!(serde_json::to_value(got).unwrap(), want);
}
