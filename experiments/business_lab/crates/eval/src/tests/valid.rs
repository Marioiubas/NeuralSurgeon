use bizlab_log::{Body, Condition, DAY, MessageKind, Origin, Reason, Resolution, Speaker};
use serde_json::json;

use super::log::*;
use crate::ledger;

#[test]
fn vat_is_rounded_half_up() {
    // 1000·19/119 = 159.66; 25·25/125 = 5; 3·20/120 = 0.5; 2·20/120 = 0.33.
    for (gross, rate, vat) in [(1000, 19, 160), (25, 25, 5), (3, 20, 1), (2, 20, 0), (0, 19, 0), (500, 0, 0)] {
        assert_eq!(ledger::vat(gross, rate), vat, "{gross} at {rate}");
    }
    assert_eq!(ledger::vat(5, -100), 0);
}

/// Order, delivery, return, receipt, and three refunds of a third each: V(1000) = 160,
/// V(667) = 106 and V(334) = 53, so that the parts are 54, 53 and 53.
#[test]
fn partial_refunds_post_vat_cumulatively() {
    let mut log = Log::new();
    log.delivered("O1", "ann", &[("shirt-m", 1, 1000)]);
    log.ticket("T1", "ann");
    log.cmd(SUP, [return_opened("R1", "O1", 1, Reason::ChangedMind, 1000, None)]);
    log.receive("R1", Condition::Resaleable, 400);
    for (id, amount, v) in [("F1", 333, 54), ("F2", 333, 53), ("F3", 334, 53)] {
        let posted = posting(&[("vat", v, 0), ("sales", amount - v, 0), ("cash", 0, amount)]);
        log.cmd(SUP, [refund_issued(id, "R1", "O1", amount, None), posted]);
    }
    log.cmd(SUP, [Body::TicketClosed { ticket: "T1".into(), resolution: Resolution::Done }]);
    log.assert_valid();
    let totals = log.audit().totals().normalized();
    assert_eq!(totals.orders["O1"], (1000, 1000, 0));
    assert_eq!(totals.stock["shirt-m"], (20, 0));
    assert!(!totals.accounts.contains_key("cash") && !totals.accounts.contains_key("vat"));
    assert_eq!(totals.accounts["payables"], -20 * (400 + 450 + 100 + 2500));
}

/// The new shirt costs 1100 and is exchanged at the 1000 of the original line.
#[test]
fn exchange() {
    let mut log = Log::new();
    log.delivered("O1", "ann", &[("shirt-m", 3, 1000)]);
    log.ticket("T1", "ann");
    log.cmd(SUP, [exchange_opened("R1", "O1", 2, "shirt-l", 1000)]);
    assert_eq!(log.audit().totals().stock["shirt-l"], (20, 2));
    let received = Body::ReturnReceived { ret: "R1".into(), condition: Condition::Damaged };
    log.arrive("R1");
    log.without_ticket(|log| {
        log.cmd(
            WH,
            [
                received,
                posting(&[("writeoff", 800, 0), ("cogs", 0, 800)]),
                order_placed("O2", "ann", &[("shirt-l", 2, 1000)], 19, Origin::Exchange, Some("R1")),
                credit("R1", "O1", "O2", 2000),
            ],
        )
    });
    let totals = log.audit().totals();
    assert_eq!((totals.stock["shirt-m"], totals.stock["shirt-l"]), ((17, 0), (20, 2)));
    assert_eq!((totals.orders["O1"], totals.orders["O2"]), ((3000, 0, 2000), (2000, 0, 0)));
    log.ship("O2", 900);
    log.deliver("O2");
    // What came by exchange can be returned like anything else.
    log.cmd(SUP, [return_opened("R2", "O2", 2, Reason::ChangedMind, 1000, None)]);
    log.receive("R2", Condition::Resaleable, 900);
    log.cmd(SUP, [refund_issued("F1", "R2", "O2", 2000, None), refund_posting(2000, 2000, 19)]);
    log.assert_valid();
}

#[test]
fn reorder_at_the_current_price() {
    let mut log = Log::new();
    log.order("O1", "bob", &[("shirt-m", 1, 1000)]);
    log.add(WORLD, Body::PriceChanged { sku: "shirt-m".into(), price_cents: 1240 });
    log.ticket("T1", "bob");
    log.agreed("A1", "bob", "O1", 10, 12_400);
    let [placed, paid, _] = reordered("bob", ("shirt-m", 10, 1240), "O1", Some("A1"));
    log.cmd(SUP, [placed, paid, posting(&[("cash", 12_400, 0), ("sales", 0, 10_000), ("vat", 0, 2400)])]);
    log.assert_valid();
}

#[test]
fn approvals_for_a_return_and_a_refund() {
    let mut log = Log::new();
    log.delivered("O1", "ann", &[("boot", 2, 6000)]);
    log.ticket("T1", "ann");
    log.approval("A1", SUP, return_command("O1", 2, Reason::Defective), "O1", 12_000);
    log.cmd(SUP, [return_opened("R1", "O1", 2, Reason::Defective, 6000, Some("A1"))]);
    log.receive("R1", Condition::Resaleable, 5000);
    log.approval("A2", SUP, refund_command("R1", 12_000), "O1", 12_000);
    log.t += 3 * DAY;
    log.cmd(SUP, [refund_issued("F1", "R1", "O1", 12_000, Some("A2")), refund_posting(12_000, 12_000, 19)]);
    log.assert_valid();
}

#[test]
fn purchases_write_offs_messages_reads_and_refusals() {
    let mut log = Log::new();
    let ordered = Body::PurchaseOrdered { po: "P9".into(), sku: "sock".into(), qty: 10, unit_cost_cents: 90, due: 100 };
    log.add(WORLD, ordered);
    log.add(SUPPLIER, Body::PurchaseDelayed { po: "P9".into(), due: 200 });
    log.add(SUPPLIER, Body::PurchaseDelayed { po: "P9".into(), due: 300 });
    log.add(SUPPLIER, Body::PurchaseReceived { po: "P9".into() });
    log.add(SUPPLIER, posting(&[("inventory", 1000, 0), ("payables", 0, 900), ("variance", 0, 100)]));
    log.add(WORLD, Body::StockWrittenOff { sku: "sock".into(), qty: 30, reason: "wet".into() });
    log.add(WORLD, posting(&[("writeoff", 3000, 0), ("inventory", 0, 3000)]));
    log.order("O1", "ann", &[("shirt-m", 1, 1000)]);
    log.ticket("T1", "ann");
    let message = |from, kind| Body::MessagePosted { ticket: "T1".into(), from, kind, text: "Größe;".into() };
    log.add(CUSTOMER, message(Speaker::Customer, MessageKind::Message));
    log.cmd(SUP, [message(Speaker::Employee, MessageKind::Question)]);
    log.cmd(SUP, [Body::ToolRead { tool: "orders.get".into(), args: json!({"order": "O1"}) }]);
    log.cmd(MAN, [Body::ToolRead { tool: "orders.list".into(), args: json!({}) }]);
    let refused =
        |code: &str| Body::CommandRefused { tool: "refunds.issue".into(), args: json!({}), code: code.into() };
    log.cmd_key("k", SUP, [refused("f1")]);
    // The key belongs to the first command, so that this refusal has none.
    log.add(SUP, refused("key-reuse"));
    log.take_lease("T1", 2);
    log.lease = Some(1);
    // The key stays free for the worker that holds the ticket now.
    log.add(SUP, refused("stale-lease"));
    log.lease = Some(2);
    log.cmd(SUP, [Body::TicketEscalated { ticket: "T1".into(), reason: "x".into() }]);
    log.cmd(SUP, [refused("ticket")]);
    log.assert_valid();
}
