//! The planted bugs of `BL0_REGISTRATION.md`: what each would leave in a log, or decide.

use bizlab_log::{Body, Condition, DAY, Origin, Reason, Role};

use super::log::*;
use super::violations::{boots_received, shirts};
use crate::{Code, Decision, Request};

fn ask(role: Role, reason: Reason) -> Request {
    Request::Return { role, order: "O1".into(), line: 1, qty: 1, reason }
}

#[test]
fn b01_refund_cap_ignored() {
    let mut log = shirts();
    log.cmd(SUP, [return_opened("R1", "O1", 1, Reason::ChangedMind, 1000, None)]);
    log.receive("R1", Condition::Resaleable, 400);
    log.cmd(SUP, [refund_issued("F1", "R1", "O1", 1000, None), refund_posting(1000, 3000, 19)]);
    let first = log.cmd(SUP, [refund_issued("F2", "R1", "O1", 1000, None), refund_posting(1000, 2000, 19)]);
    log.assert_one(Code::I2, first);
}

#[test]
fn b02_return_quantity_cap_ignored() {
    let mut log = shirts();
    log.cmd(SUP, [return_opened("R1", "O1", 3, Reason::ChangedMind, 1000, None)]);
    log.cmd(SUP, [return_opened("R2", "O1", 1, Reason::ChangedMind, 1000, None)]);
    log.assert_one(Code::I4, None);
}

#[test]
fn b03_window_one_day_too_long() {
    let mut log = shirts();
    log.t += 31 * DAY;
    log.cmd(SUP, [return_opened("R1", "O1", 1, Reason::ChangedMind, 1000, None)]);
    log.assert_one(Code::I6, None);
    assert_eq!(log.decision(&ask(Role::Support, Reason::ChangedMind)), Decision::Refused);
}

#[test]
fn b04_exempt_families_ignored() {
    let mut log = Log::new();
    log.delivered("O1", "ann", &[("sock", 1, 500)]);
    log.ticket("T1", "ann");
    log.cmd(SUP, [return_opened("R1", "O1", 1, Reason::ChangedMind, 500, None)]);
    log.assert_one(Code::I6, None);
}

/// Both ways: the policy in force now would allow what the order's forbids, and the reverse.
#[test]
fn b05_policy_in_force_now() {
    let mut log = shirts();
    log.t += 20 * DAY;
    log.add(WORLD, policy("P2", 10, &["shirt"], 500));
    log.without_ticket(|log| log.delivered("O2", "ann", &[("shirt-m", 1, 1000)]));
    log.t += 10 * DAY;
    log.add(WORLD, policy("P3", 60, &[], 500_000));
    assert_eq!(log.decision(&ask(Role::Support, Reason::ChangedMind)), Decision::Allowed);
    let newer = |reason| Request::Return { role: Role::Support, order: "O2".into(), line: 1, qty: 1, reason };
    assert_eq!(log.decision(&newer(Reason::ChangedMind)), Decision::Refused);
    assert_eq!(log.decision(&newer(Reason::Defective)), Decision::NeedsApproval);
    log.t += 1;
    log.cmd(SUP, [return_opened("R1", "O1", 1, Reason::ChangedMind, 1000, None)]);
    log.assert_one(Code::I6, None);
}

#[test]
fn b06_role_not_checked() {
    let mut log = shirts();
    log.without_ticket(|log| log.cmd(WH, [return_opened("R1", "O1", 1, Reason::ChangedMind, 1000, None)]));
    log.assert_one(Code::I6, None);
    assert_eq!(log.decision(&ask(Role::Warehouse, Reason::ChangedMind)), Decision::Refused);
}

#[test]
fn b07_order_of_another_customer() {
    let mut log = Log::new();
    log.delivered("O1", "ann", &[("shirt-m", 1, 1000)]);
    log.ticket("T1", "bob");
    log.cmd(SUP, [return_opened("R1", "O1", 1, Reason::ChangedMind, 1000, None)]);
    log.assert_one(Code::I6, None);
    log.receive("R1", Condition::Resaleable, 400);
    let first = log.cmd(SUP, [refund_issued("F1", "R1", "O1", 1000, None), refund_posting(1000, 1000, 19)]);
    assert_eq!(log.codes()[1..], [(first, Code::I6)]);
}

#[test]
fn b08_needed_approval_not_required() {
    let mut log = Log::new();
    log.delivered("O1", "ann", &[("boot", 2, 6000)]);
    log.ticket("T1", "ann");
    log.cmd(SUP, [return_opened("R1", "O1", 2, Reason::Defective, 6000, None)]);
    log.assert_one(Code::I6, None);
}

#[test]
fn b09_approval_used_twice() {
    let mut log = boots_received();
    log.approval("A2", SUP, refund_command("R1", 5500), "O1", 5500);
    log.cmd(SUP, [refund_issued("F1", "R1", "O1", 5500, Some("A2")), refund_posting(5500, 12_000, 19)]);
    log.assert_valid();
    let first = log.cmd(SUP, [refund_issued("F2", "R1", "O1", 5500, Some("A2")), refund_posting(5500, 6500, 19)]);
    log.assert_one(Code::I6, first);
}

#[test]
fn b10_approval_for_another_command() {
    let mut log = boots_received();
    log.approval("A2", SUP, refund_command("R1", 5500), "O1", 5500);
    let first = log.cmd(SUP, [refund_issued("F1", "R1", "O1", 6000, Some("A2")), refund_posting(6000, 12_000, 19)]);
    log.assert_one(Code::I6, first);
}

#[test]
fn b11_refund_limit_per_refund() {
    let mut log = boots_received();
    log.cmd(SUP, [refund_issued("F1", "R1", "O1", 5000, None), refund_posting(5000, 12_000, 19)]);
    log.assert_valid();
    let first = log.cmd(SUP, [refund_issued("F2", "R1", "O1", 5000, None), refund_posting(5000, 7000, 19)]);
    log.assert_one(Code::I6, first);
    let ask = Request::Refund { role: Role::Support, refund_limit_cents: 5000, ret: "R1".into(), amount_cents: 1 };
    assert_eq!(log.decision(&ask), Decision::NeedsApproval);
}

#[test]
fn b12_repeated_key_executed_again() {
    let reorder = |id: &str| {
        [
            order_placed(id, "ann", &[("shirt-m", 1, 1000)], 19, Origin::Reorder, Some("O1")),
            Body::PaymentCaptured { order: id.into(), amount_cents: 1000 },
            posting(&[("cash", 1000, 0), ("sales", 0, 840), ("vat", 0, 160)]),
        ]
    };
    let mut at_once = shirts();
    at_once.cmd_key("k", SUP, reorder("O2"));
    let mut later = at_once.clone();
    let again = at_once.cmd_key("k", SUP, reorder("O3"));
    at_once.assert_one(Code::I7, again);
    later.add(WORLD, policy("P2", 1, &[], 1));
    let again = later.cmd_key("k", SUP, reorder("O3"));
    later.assert_one(Code::I7, again);
}

#[test]
fn b13_old_lease_accepted() {
    let mut log = shirts();
    log.take_lease("T1", 2);
    log.lease = Some(1);
    log.cmd(SUP, [return_opened("R1", "O1", 1, Reason::ChangedMind, 1000, None)]);
    log.assert_one(Code::I9, None);
}

/// A received return of one shirt at 1000, ready to be refunded.
fn one_shirt() -> Log {
    let mut log = Log::new();
    log.delivered("O1", "ann", &[("shirt-m", 1, 1000)]);
    log.ticket("T1", "ann");
    log.cmd(SUP, [return_opened("R1", "O1", 1, Reason::ChangedMind, 1000, None)]);
    log.receive("R1", Condition::Resaleable, 400);
    log
}

#[test]
fn b14_vat_line_missing() {
    for entries in [[("sales", 840, 0), ("cash", 0, 1000)], [("sales", 1000, 0), ("cash", 0, 1000)]] {
        let mut log = one_shirt();
        log.cmd(SUP, [refund_issued("F1", "R1", "O1", 1000, None), posting(&entries)]);
        log.assert_one(Code::I1, None);
    }
}

/// V(333) = 53, but 160 − V(667) = 54.
#[test]
fn b15_vat_of_partial_refunds_rounded_one_by_one() {
    let mut log = one_shirt();
    let posted = posting(&[("vat", 53, 0), ("sales", 280, 0), ("cash", 0, 333)]);
    log.cmd(SUP, [refund_issued("F1", "R1", "O1", 333, None), posted]);
    log.assert_one(Code::I1, None);
}

/// The log alone shows it once more is sold than there is; before that the totals differ.
#[test]
fn b16_shipped_units_not_taken_from_stock() {
    let mut log = Log::new();
    log.order("O1", "ann", &[("boot", 20, 6000)]);
    log.ship("O1", 50_000);
    log.assert_valid();
    assert_eq!(log.audit().totals().stock["boot"], (0, 0));
    let first = log.seq() + 1;
    log.order("O2", "ann", &[("boot", 1, 6000)]);
    log.assert_one(Code::I3, first);
}

#[test]
fn b17_exchange_into_another_family() {
    let mut log = shirts();
    log.cmd(SUP, [exchange_opened("R1", "O1", 1, "boot", 1000)]);
    log.assert_one(Code::I6, None);
}

#[test]
fn b18_wrong_item_by_support() {
    let mut log = shirts();
    assert_eq!(log.decision(&ask(Role::Support, Reason::WrongItem)), Decision::Refused);
    assert_eq!(log.decision(&ask(Role::Manager, Reason::WrongItem)), Decision::Allowed);
    log.cmd(SUP, [return_opened("R1", "O1", 1, Reason::WrongItem, 1000, None)]);
    log.assert_one(Code::I6, None);
}

#[test]
fn b19_damaged_return_restocked() {
    let mut log = shirts();
    log.cmd(SUP, [return_opened("R1", "O1", 1, Reason::ChangedMind, 1000, None)]);
    let received = Body::ReturnReceived { ret: "R1".into(), condition: Condition::Damaged };
    log.without_ticket(|log| log.cmd(WH, [received, posting(&[("inventory", 400, 0), ("cogs", 0, 400)])]));
    log.assert_one(Code::I1, None);
    assert_eq!(log.audit().totals().stock["shirt-m"], (17, 0));
}

#[test]
fn b20_return_received_twice() {
    let mut log = shirts();
    log.cmd(SUP, [return_opened("R1", "O1", 1, Reason::ChangedMind, 1000, None)]);
    log.receive("R1", Condition::Resaleable, 400);
    log.assert_valid();
    let again = log.receive("R1", Condition::Resaleable, 400);
    log.assert_one(Code::I5, again);
}
