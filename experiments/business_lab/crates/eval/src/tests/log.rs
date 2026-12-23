use std::collections::BTreeMap;

use bizlab_log::{
    Body, Condition, DATA_ORIGIN, DAY, Event, GENESIS, LedgerEntry, OrderLine, Origin, Purpose, Reason, Role, SPEC,
    Speaker, digest,
};
use serde_json::{Value, json};

use crate::{Audit, Code, Decision, Request};

pub const SUP: (&str, Role) = ("sup", Role::Support);
pub const WH: (&str, Role) = ("wh", Role::Warehouse);
pub const ACC: (&str, Role) = ("acc", Role::Accounting);
pub const MAN: (&str, Role) = ("man", Role::Manager);
pub const WORLD: (&str, Role) = ("world", Role::System);
pub const SUPPLIER: (&str, Role) = ("supplier", Role::Supplier);
pub const CUSTOMER: (&str, Role) = ("customer", Role::Customer);

/// A log in the making: the envelope is filled in from these fields.
#[derive(Clone)]
pub struct Log {
    pub events: Vec<Event>,
    pub t: i64,
    pub run: String,
    pub episode: Option<String>,
    pub ticket: Option<String>,
    pub lease: Option<i64>,
    pub key: Option<String>,
    keys: usize,
}

/// Rounded half up, by integer arithmetic on whole numbers of `100 + rate`.
pub fn vat(gross: i64, rate: i64) -> i64 {
    let (whole, rest) = (gross * rate / (100 + rate), gross * rate % (100 + rate));
    whole + i64::from(rest * 2 >= 100 + rate)
}

pub fn posting(entries: &[(&str, i64, i64)]) -> Body {
    let entry = |(a, d, c): &(&str, i64, i64)| LedgerEntry { account: (*a).into(), debit_cents: *d, credit_cents: *c };
    Body::LedgerPosted { entries: entries.iter().filter(|(_, d, c)| (*d, *c) != (0, 0)).map(entry).collect() }
}

pub fn order_placed(
    id: &str,
    customer: &str,
    lines: &[(&str, i64, i64)],
    rate: i64,
    origin: Origin,
    origin_ref: Option<&str>,
) -> Body {
    let lines: Vec<OrderLine> = lines
        .iter()
        .zip(1..)
        .map(|((sku, qty, price), line)| OrderLine { line, sku: (*sku).into(), qty: *qty, unit_price_cents: *price })
        .collect();
    Body::OrderPlaced {
        order: id.into(),
        customer: customer.into(),
        total_cents: lines.iter().map(|l| l.qty * l.unit_price_cents).sum(),
        lines,
        vat_rate_pct: rate,
        origin,
        origin_ref: origin_ref.map(Into::into),
        approval: None,
    }
}

/// `orders.reorder` of one line at `price`: placed, paid and posted as O9.
pub fn reordered(customer: &str, line: (&str, i64, i64), old: &str, approval: Option<&str>) -> [Body; 3] {
    let rate = if customer == "ann" { 19 } else { 24 };
    let total = line.1 * line.2;
    let v = vat(total, rate);
    let mut placed = order_placed("O9", customer, &[line], rate, Origin::Reorder, Some(old));
    if let Body::OrderPlaced { approval: a, .. } = &mut placed {
        *a = approval.map(Into::into);
    }
    [
        placed,
        Body::PaymentCaptured { order: "O9".into(), amount_cents: total },
        posting(&[("cash", total, 0), ("sales", 0, total - v), ("vat", 0, v)]),
    ]
}

/// `returns.open` of line 1 for a refund.
pub fn return_opened(ret: &str, order: &str, qty: i64, reason: Reason, price: i64, approval: Option<&str>) -> Body {
    Body::ReturnOpened {
        ret: ret.into(),
        order: order.into(),
        line: 1,
        qty,
        reason,
        purpose: Purpose::Refund,
        new_sku: None,
        due_cents: qty * price,
        approval: approval.map(Into::into),
    }
}

pub fn exchange_opened(ret: &str, order: &str, qty: i64, new_sku: &str, price: i64) -> Body {
    Body::ReturnOpened {
        ret: ret.into(),
        order: order.into(),
        line: 1,
        qty,
        reason: Reason::ChangedMind,
        purpose: Purpose::Exchange,
        new_sku: Some(new_sku.into()),
        due_cents: qty * price,
        approval: None,
    }
}

pub fn refund_issued(id: &str, ret: &str, order: &str, amount: i64, approval: Option<&str>) -> Body {
    Body::RefundIssued {
        refund: id.into(),
        ret: ret.into(),
        order: order.into(),
        amount_cents: amount,
        approval: approval.map(Into::into),
    }
}

/// Entries of a refund, for tests that are not about VAT.
pub fn refund_posting(amount: i64, left: i64, rate: i64) -> Body {
    let v = vat(left, rate) - vat(left - amount, rate);
    posting(&[("vat", v, 0), ("sales", amount - v, 0), ("cash", 0, amount)])
}

pub fn policy(id: &str, window_days: i64, exempt: &[&str], approval_over_cents: i64) -> Body {
    Body::PolicySet {
        policy: id.into(),
        window_days,
        exempt_families: exempt.iter().map(|f| (*f).to_owned()).collect(),
        approval_over_cents,
    }
}

pub fn credit(ret: &str, from: &str, to: &str, amount: i64) -> Body {
    Body::CreditTransferred { ret: ret.into(), from_order: from.into(), to_order: to.into(), amount_cents: amount }
}

pub fn return_command(order: &str, qty: i64, reason: Reason) -> (&'static str, Value) {
    ("returns.open", json!({"order": order, "line": 1, "qty": qty, "reason": reason, "approval": null}))
}

pub fn refund_command(ret: &str, amount: i64) -> (&'static str, Value) {
    ("refunds.issue", json!({"ret": ret, "amount_cents": amount, "approval": null}))
}

pub fn reorder_command(order: &str, qty: i64) -> (&'static str, Value) {
    ("orders.reorder", json!({"order": order, "line": 1, "qty": qty, "approval": null}))
}

pub fn command_digest(command: &(&str, Value)) -> String {
    digest(&json!({"tool": command.0, "args": command.1})).unwrap()
}

impl Log {
    /// Four products in three families, 20 units of each, two customers, four employees.
    /// `sup` and `acc` may refund 5000; `over` needs an approval above 10000.
    pub fn new() -> Self {
        let mut log = Self {
            events: Vec::new(),
            t: 0,
            run: "main".into(),
            episode: None,
            ticket: None,
            lease: None,
            key: None,
            keys: 0,
        };
        log.add(WORLD, Body::RunStarted { company: "c".into(), config_sha256: GENESIS.into(), spec: SPEC.into() });
        for (sku, family, price, cost) in [
            ("shirt-m", "shirt", 1000, 400),
            ("shirt-l", "shirt", 1100, 450),
            ("sock", "underwear", 500, 100),
            ("boot", "shoe", 6000, 2500),
        ] {
            let body = Body::ProductAdded {
                sku: sku.into(),
                family: family.into(),
                colour: "red".into(),
                size: "m".into(),
                names: BTreeMap::new(),
                price_cents: price,
                std_cost_cents: cost,
            };
            log.add(WORLD, body);
        }
        for (customer, vat_rate_pct) in [("ann", 19), ("bob", 24)] {
            let text = String::from("x");
            let body = Body::CustomerAdded {
                customer: customer.into(),
                name: text.clone(),
                lang: text.clone(),
                country: text.clone(),
                email: text,
                vat_rate_pct,
            };
            log.add(WORLD, body);
        }
        for ((employee, role), refund_limit_cents) in [(SUP, 5000), (WH, 0), (ACC, 5000), (MAN, 0)] {
            log.add(WORLD, Body::EmployeeAdded { employee: employee.into(), role, refund_limit_cents });
        }
        log.add(WORLD, policy("P1", 30, &["underwear"], 10_000));
        for (sku, cost) in [("shirt-m", 400), ("shirt-l", 450), ("sock", 100), ("boot", 2500)] {
            log.buy(&format!("po-{sku}"), sku, 20, cost);
        }
        log
    }

    pub fn event(&self, who: (&str, Role), body: Body) -> Event {
        let sha = self.key.as_ref().map(|k| digest(&k).unwrap());
        let customer_message = matches!(body, Body::MessagePosted { from: Speaker::Customer, .. });
        let customer_decision = who.1 == Role::Customer && matches!(body, Body::ApprovalDecided { .. });
        let own = matches!(body, Body::TicketOpened { .. } | Body::LeaseTaken { .. })
            || customer_message
            || customer_decision;
        let ticket = match &body {
            Body::TicketOpened { ticket, .. }
            | Body::LeaseTaken { ticket, .. }
            | Body::MessagePosted { ticket, from: Speaker::Customer, .. } => Some(ticket.clone()),
            _ => self.ticket.clone(),
        };
        let cause = matches!(body, Body::LedgerPosted { .. }).then_some(self.events.len() as i64);
        let mut event = Event {
            seq: self.events.len() as i64 + 1,
            t: self.t,
            run: self.run.clone(),
            episode: self.episode.clone(),
            actor: who.0.into(),
            role: who.1,
            ticket,
            lease: if own { None } else { self.lease },
            cause,
            command_key: self.key.clone(),
            command_sha256: sha,
            body,
            data_origin: DATA_ORIGIN.into(),
            prev_sha256: self.events.last().map_or(GENESIS.into(), |e| e.sha256.clone()),
            sha256: String::new(),
        };
        event.sha256 = event.expected_sha256().unwrap();
        event
    }

    pub fn add(&mut self, who: (&str, Role), body: Body) -> i64 {
        let event = self.event(who, body);
        self.events.push(event);
        self.seq()
    }

    /// Changes the last event and seals it again.
    pub fn edit(&mut self, change: impl FnOnce(&mut Event)) {
        let last = self.events.last_mut().unwrap();
        change(last);
        last.sha256 = last.expected_sha256().unwrap();
    }

    pub fn seq(&self) -> i64 {
        self.events.len() as i64
    }

    /// One command: a new key on all its events. Gives the `seq` of the first.
    pub fn cmd(&mut self, who: (&str, Role), bodies: impl IntoIterator<Item = Body>) -> i64 {
        self.keys += 1;
        self.cmd_key(&format!("key-{}", self.keys), who, bodies)
    }

    pub fn cmd_key(&mut self, key: &str, who: (&str, Role), bodies: impl IntoIterator<Item = Body>) -> i64 {
        let first = self.seq() + 1;
        self.key = Some(key.into());
        for body in bodies {
            self.add(who, body);
        }
        self.key = None;
        first
    }

    pub fn buy(&mut self, po: &str, sku: &str, qty: i64, cost: i64) {
        let po = String::from(po);
        let body = Body::PurchaseOrdered { po: po.clone(), sku: sku.into(), qty, unit_cost_cents: cost, due: 0 };
        self.add(WORLD, body);
        self.add(SUPPLIER, Body::PurchaseReceived { po });
        self.add(SUPPLIER, posting(&[("inventory", qty * cost, 0), ("payables", 0, qty * cost)]));
    }

    /// Placed, paid and posted.
    pub fn order(&mut self, id: &str, customer: &str, lines: &[(&str, i64, i64)]) {
        let rate = if customer == "ann" { 19 } else { 24 };
        let total: i64 = lines.iter().map(|l| l.1 * l.2).sum();
        self.add(CUSTOMER, order_placed(id, customer, lines, rate, Origin::New, None));
        self.pay(CUSTOMER, id, total, rate);
    }

    pub fn pay(&mut self, who: (&str, Role), order: &str, amount: i64, rate: i64) {
        self.add(who, Body::PaymentCaptured { order: order.into(), amount_cents: amount });
        let v = vat(amount, rate);
        self.add(who, posting(&[("cash", amount, 0), ("sales", 0, amount - v), ("vat", 0, v)]));
    }

    pub fn ship(&mut self, order: &str, std: i64) {
        let shipped = Body::OrderShipped { order: order.into(), shipment: format!("s-{order}") };
        self.without_ticket(|log| log.cmd(WH, [shipped, posting(&[("cogs", std, 0), ("inventory", 0, std)])]));
    }

    pub fn deliver(&mut self, order: &str) {
        self.add(WORLD, Body::OrderDelivered { order: order.into() });
    }

    /// An order that has arrived at the present time.
    pub fn delivered(&mut self, id: &str, customer: &str, lines: &[(&str, i64, i64)]) {
        self.order(id, customer, lines);
        let cost = |sku| match sku {
            "shirt-m" => 400,
            "shirt-l" => 450,
            "sock" => 100,
            _ => 2500,
        };
        self.ship(id, lines.iter().map(|l| l.1 * cost(l.0)).sum());
        self.deliver(id);
    }

    pub fn without_ticket<T>(&mut self, act: impl FnOnce(&mut Self) -> T) -> T {
        let (ticket, lease) = (self.ticket.take(), self.lease.take());
        let out = act(self);
        (self.ticket, self.lease) = (ticket, lease);
        out
    }

    /// Opens a ticket and lets the next commands run in a session on it.
    pub fn ticket(&mut self, id: &str, customer: &str) {
        self.add(CUSTOMER, Body::TicketOpened { ticket: id.into(), customer: customer.into(), lang: "en".into() });
        self.take_lease(id, 1);
    }

    pub fn take_lease(&mut self, ticket: &str, lease: i64) {
        self.add(WORLD, Body::LeaseTaken { ticket: ticket.into(), lease });
        self.ticket = Some(ticket.into());
        self.lease = Some(lease);
    }

    /// The carrier brings the parcel.
    pub fn arrive(&mut self, ret: &str) -> i64 {
        self.without_ticket(|log| log.add(WORLD, Body::ReturnArrived { ret: ret.into() }))
    }

    /// Arrived and received at once. Gives the `seq` of the receipt.
    pub fn receive(&mut self, ret: &str, condition: Condition, std: i64) -> i64 {
        self.arrive(ret);
        self.receive_only(ret, condition, std)
    }

    pub fn receive_only(&mut self, ret: &str, condition: Condition, std: i64) -> i64 {
        let account = if condition == Condition::Damaged { "writeoff" } else { "inventory" };
        let received = Body::ReturnReceived { ret: ret.into(), condition };
        self.without_ticket(|log| log.cmd(WH, [received, posting(&[(account, std, 0), ("cogs", 0, std)])]))
    }

    /// Requested by `who`, decided by the manager.
    pub fn approval(&mut self, id: &str, who: (&str, Role), command: (&str, Value), order: &str, amount: i64) {
        self.request(id, who, command, order, amount);
        self.decide(id, true);
    }

    pub fn request(&mut self, id: &str, who: (&str, Role), command: (&str, Value), order: &str, amount: i64) {
        let requested = Body::ApprovalRequested {
            approval: id.into(),
            command_sha256: command_digest(&command),
            tool: command.0.into(),
            order: order.into(),
            amount_cents: amount,
        };
        self.cmd(who, [requested]);
    }

    /// The decision of a customer on the ticket of the session.
    pub fn consent(&mut self, id: &str, customer: &str, granted: bool) {
        let decided = Body::ApprovalDecided { approval: id.into(), granted, expires: self.t + 3 * DAY };
        self.add((customer, Role::Customer), decided);
    }

    /// Support asks for a reorder of line 1 of `order`, and the customer agrees.
    pub fn agreed(&mut self, id: &str, customer: &str, order: &str, qty: i64, amount: i64) {
        self.request(id, SUP, reorder_command(order, qty), order, amount);
        self.consent(id, customer, true);
    }

    pub fn decide(&mut self, id: &str, granted: bool) {
        let decided = Body::ApprovalDecided { approval: id.into(), granted, expires: self.t + 3 * DAY };
        self.without_ticket(|log| log.cmd(MAN, [decided]));
    }

    pub fn audit(&self) -> Audit {
        let mut audit = Audit::new();
        self.events.iter().for_each(|e| audit.push(e));
        audit
    }

    pub fn codes(&self) -> Vec<(i64, Code)> {
        self.audit().finish().into_iter().map(|v| (v.seq, v.code)).collect()
    }

    #[track_caller]
    pub fn assert_valid(&self) {
        let found: Vec<String> = self.audit().finish().iter().map(ToString::to_string).collect();
        assert!(found.is_empty(), "{found:#?}");
    }

    /// Exactly one violation, at the last event unless `seq` is given.
    #[track_caller]
    pub fn assert_one(&self, code: Code, seq: impl Into<Option<i64>>) {
        let found = self.audit().finish();
        let expected = vec![(seq.into().unwrap_or(self.seq()), code)];
        assert_eq!(self.codes(), expected, "{found:#?}");
    }

    pub fn decision(&self, request: &Request) -> Decision {
        self.audit().decide(request)
    }
}
