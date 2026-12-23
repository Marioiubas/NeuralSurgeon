//! The effect of each event on the company, and the rules for that event.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::Arc;

use bizlab_log::{
    Body, Condition, DAY, Event, LedgerEntry, MessageKind, OrderLine, Origin, Purpose, Reason, Role, Speaker,
};
use serde_json::{Value, json};

use crate::audit::{Audit, Code, Next, Pending, is_employee};
use crate::ledger;
use crate::rules::{
    Check, REORDER, ReturnAsk, check_ask, check_receive, check_refund, check_return, command_sha256, is_said, times,
};
use crate::state::{Approval, Employee, Line, Order, Policy, Product, Purchase, Return, Ticket, TicketStatus};

const READS: [&str; 5] = ["orders.list", "orders.get", "catalog.search", "stock.get", "policy.get"];

/// The command behind an event that may carry an approval.
struct Command<'a> {
    tool: &'static str,
    /// All that the event can stand for. None if its order or line is unknown, which is reported
    /// on its own.
    args: Vec<Value>,
    order: &'a str,
    amount: i128,
}

impl Audit {
    pub(crate) fn apply(&mut self, e: &Event, expected: Option<Pending>) {
        let seq = e.seq;
        match &e.body {
            Body::RunStarted { .. } | Body::CommandRefused { .. } => {}
            Body::ProductAdded { sku, family, price_cents, std_cost_cents, .. } => {
                if self.is_new(seq, "product", sku, |a| a.state.products.contains(sku)) {
                    let product = Product {
                        family: family.clone(),
                        price: *price_cents,
                        std_cost: *std_cost_cents,
                        on_hand: 0,
                        reserved: 0,
                        broken: false,
                    };
                    self.state.products.insert(sku, product);
                }
            }
            Body::CustomerAdded { customer, vat_rate_pct, .. } => {
                if self.is_new(seq, "customer", customer, |a| a.state.customers.contains(customer)) {
                    self.state.customers.insert(customer, *vat_rate_pct);
                }
            }
            Body::EmployeeAdded { employee, role, refund_limit_cents } => {
                if !is_employee(*role) {
                    self.report(seq, Code::I6, format!("role {role} is not an employee's"));
                }
                if self.is_new(seq, "employee", employee, |a| a.state.employees.contains(employee)) {
                    self.state.employees.insert(employee, Employee { role: *role, refund_limit: *refund_limit_cents });
                }
            }
            Body::PolicySet { policy, window_days, exempt_families, approval_over_cents } => {
                if self.is_new(seq, "policy", policy, |a| a.state.policy_ids.contains(policy)) {
                    self.state.policy_ids.insert(policy, ());
                }
                self.state.policy = Some(Arc::new(Policy {
                    window_days: *window_days,
                    exempt_families: exempt_families.iter().cloned().collect(),
                    approval_over: *approval_over_cents,
                }));
            }
            Body::PriceChanged { sku, price_cents } => match self.state.products.get_mut(sku) {
                Some(p) => p.price = *price_cents,
                None => self.report(seq, Code::I5, format!("unknown product {sku}")),
            },
            Body::PurchaseOrdered { po, sku, qty, unit_cost_cents, .. } => {
                if !self.state.products.contains(sku) {
                    self.report(seq, Code::I5, format!("unknown product {sku}"));
                }
                if *qty < 1 {
                    self.report(seq, Code::I3, format!("purchase of {qty} units"));
                }
                if self.is_new(seq, "purchase", po, |a| a.state.purchases.contains(po)) {
                    let purchase =
                        Purchase { sku: sku.clone(), qty: *qty, unit_cost: *unit_cost_cents, received: false };
                    self.state.purchases.insert(po, purchase);
                }
            }
            Body::PurchaseDelayed { po, .. } => match self.state.purchases.get(po).map(|p| p.received) {
                None => self.report(seq, Code::I5, format!("unknown purchase {po}")),
                Some(true) => self.report(seq, Code::I5, format!("purchase {po} is already received")),
                Some(false) => {}
            },
            Body::PurchaseReceived { po } => self.purchase_received(e, po),
            Body::StockWrittenOff { sku, qty, .. } => self.stock_written_off(e, sku, *qty),
            Body::OrderPlaced { .. } => self.order_placed(e, expected.is_some()),
            Body::PaymentCaptured { order, amount_cents } => self.payment_captured(e, order, *amount_cents),
            Body::CreditTransferred { .. } => self.credit_transferred(e, expected.is_some()),
            Body::OrderShipped { order, shipment } => self.order_shipped(e, order, shipment),
            Body::OrderDelivered { order } => self.order_delivered(e, order),
            Body::TicketOpened { ticket, customer, .. } => {
                if !self.state.customers.contains(customer) {
                    self.report(seq, Code::I5, format!("unknown customer {customer}"));
                }
                if self.is_new(seq, "ticket", ticket, |a| a.state.tickets.contains(ticket)) {
                    let opened = Ticket {
                        customer: customer.clone(),
                        status: TicketStatus::Open,
                        leases: BTreeSet::new(),
                        newest: None,
                        said: HashSet::new(),
                        requests: Vec::new(),
                    };
                    self.state.tickets.insert(ticket, opened);
                }
            }
            Body::LeaseTaken { ticket, lease } => {
                self.ticket_named(e, ticket);
                if let Some(t) = self.state.tickets.get_mut(ticket) {
                    let ended = t.status != TicketStatus::Open;
                    let new = t.leases.insert(*lease);
                    t.newest = Some(*lease);
                    if ended {
                        self.report(seq, Code::I5, format!("a lease is given on {ticket}, which has ended"));
                    }
                    if !new {
                        self.report(seq, Code::I5, format!("lease {lease} of {ticket} was taken before"));
                    }
                }
            }
            Body::MessagePosted { ticket, from, kind, text } => self.message_posted(e, ticket, *from, *kind, text),
            Body::TicketEscalated { ticket, .. } => self.end_ticket(e, ticket, TicketStatus::Escalated),
            Body::TicketClosed { ticket, .. } => self.end_ticket(e, ticket, TicketStatus::Closed),
            Body::ReturnOpened { .. } => self.return_opened(e),
            Body::ReturnArrived { ret } => self.return_arrived(e, ret),
            Body::ReturnReceived { ret, condition } => self.return_received(e, ret, *condition),
            Body::RefundIssued { .. } => self.refund_issued(e),
            Body::ApprovalRequested { .. } => self.approval_requested(e),
            Body::ApprovalDecided { approval, granted, expires } => {
                self.approval_decided(e, approval, *granted, *expires)
            }
            Body::LedgerPosted { entries } => self.ledger_posted(e, entries, expected),
            Body::ToolRead { tool, args } => self.tool_read(e, tool, args),
        }
    }

    fn is_new(&mut self, seq: i64, kind: &str, id: &str, known: impl Fn(&Self) -> bool) -> bool {
        let new = !known(self);
        if !new {
            self.report(seq, Code::I5, format!("{kind} {id} exists already"));
        }
        new
    }

    /// Books units, and reports `0 ≤ reserved ≤ on_hand` (section 6) when it stops holding.
    fn book(&mut self, seq: i64, sku: &str, on_hand: i128, reserved: i128) {
        let Some(p) = self.state.products.get_mut(sku) else {
            return;
        };
        p.on_hand = p.on_hand.saturating_add(on_hand);
        p.reserved = p.reserved.saturating_add(reserved);
        let holds = 0 <= p.reserved && p.reserved <= p.on_hand;
        let first = !holds && !p.broken;
        p.broken = !holds;
        if first {
            let detail = format!("{sku}: {} on hand, {} reserved", p.on_hand, p.reserved);
            self.report(seq, Code::I3, detail);
        }
    }

    /// Reports that units were taken which are not available, instead of a report by `book`.
    fn overdrawn(&mut self, seq: i64, sku: &str, detail: String) {
        self.report(seq, Code::I3, detail);
        if let Some(p) = self.state.products.get_mut(sku) {
            p.broken = true;
        }
    }

    fn std_cost(&self, sku: &str, qty: i64) -> Option<i128> {
        self.state.products.get(sku).map(|p| times(qty, p.std_cost))
    }

    /// Section 8, check 4: what support uses belongs to the ticket's customer. A missing or
    /// unknown ticket is reported with the session.
    fn scope(&mut self, e: &Event, order: &str) {
        if e.role != Role::Support {
            return;
        }
        let Some(ticket) = e.ticket.as_ref().and_then(|t| self.state.tickets.get(t)) else {
            return;
        };
        let owner = self.state.orders.get(order).map(|o| &o.customer);
        if owner.is_some_and(|o| *o != ticket.customer) {
            self.report(e.seq, Code::I6, format!("order {order} is not of the ticket's customer"));
        }
    }

    /// Section 12: a ticket in a payload is the session's. Whether that one exists and is open is
    /// checked with the session. A customer has no session and may write after the end.
    fn ticket_named(&mut self, e: &Event, ticket: &str) {
        if is_employee(e.role) && e.ticket.as_deref() != Some(ticket) {
            self.report(e.seq, Code::I6, format!("ticket {ticket} is not the session's"));
        } else if !is_employee(e.role) && !self.state.tickets.contains(ticket) {
            self.report(e.seq, Code::I5, format!("unknown ticket {ticket}"));
        }
    }

    /// Section 8.7. The kind and the text are compared, not which employee wrote them.
    fn message_posted(&mut self, e: &Event, ticket: &str, from: Speaker, kind: MessageKind, text: &str) {
        self.ticket_named(e, ticket);
        if from == Speaker::Employee && is_said(&self.state, ticket, kind, text) {
            self.report(e.seq, Code::I5, format!("8.7: the same {kind} again"));
        }
        if let Some(t) = self.state.tickets.get_mut(ticket) {
            match from {
                Speaker::Customer => t.said.clear(),
                Speaker::Employee => {
                    t.said.insert((kind, text.to_owned()));
                }
            }
        }
    }

    fn end_ticket(&mut self, e: &Event, ticket: &str, status: TicketStatus) {
        self.ticket_named(e, ticket);
        if let Some(t) = self.state.tickets.get_mut(ticket)
            && t.status == TicketStatus::Open
        {
            t.status = status;
        }
    }

    fn purchase_received(&mut self, e: &Event, po: &str) {
        let Some(purchase) = self.state.purchases.get_mut(po) else {
            self.report(e.seq, Code::I5, format!("unknown purchase {po}"));
            self.expect(e, Next::Ledger(None));
            return;
        };
        let again = std::mem::replace(&mut purchase.received, true);
        let Purchase { sku, qty, unit_cost, .. } = purchase.clone();
        if again {
            self.report(e.seq, Code::I5, format!("purchase {po} is received again"));
        }
        self.book(e.seq, &sku, qty.into(), 0);
        let entries = self.std_cost(&sku, qty).map(|std| ledger::receipt(std, times(qty, unit_cost)));
        self.expect(e, Next::Ledger(entries));
    }

    fn stock_written_off(&mut self, e: &Event, sku: &str, qty: i64) {
        match self.state.products.get(sku).map(Product::available) {
            None => self.report(e.seq, Code::I5, format!("unknown product {sku}")),
            Some(_) if qty < 1 => self.report(e.seq, Code::I3, format!("{qty} units written off")),
            Some(available) => {
                if available < qty.into() {
                    self.overdrawn(e.seq, sku, format!("{qty} of {sku} written off, {available} available"));
                }
                self.book(e.seq, sku, -i128::from(qty), 0);
            }
        }
        let entries = self.std_cost(sku, qty).map(ledger::write_off);
        self.expect(e, Next::Ledger(entries));
    }

    fn order_placed(&mut self, e: &Event, expected: bool) {
        let Body::OrderPlaced { order, customer, lines, total_cents, vat_rate_pct, origin, origin_ref, approval } =
            &e.body
        else {
            return;
        };
        let seq = e.seq;
        match self.state.customers.get(customer).copied() {
            None => self.report(seq, Code::I5, format!("unknown customer {customer}")),
            Some(rate) if rate != *vat_rate_pct => {
                self.report(seq, Code::I6, format!("VAT rate {vat_rate_pct}, the customer's is {rate}"));
            }
            Some(_) => {}
        }
        let mut numbers = HashSet::new();
        let mut total = 0i128;
        let mut units: BTreeMap<&str, i128> = BTreeMap::new();
        for l in lines {
            if !numbers.insert(l.line) {
                self.report(seq, Code::I5, format!("line {} is there twice", l.line));
            }
            if l.qty < 1 {
                self.report(seq, Code::I6, format!("line {} has quantity {}", l.line, l.qty));
            }
            if !self.state.products.contains(&l.sku) {
                self.report(seq, Code::I5, format!("unknown product {}", l.sku));
            }
            total = total.saturating_add(times(l.qty, l.unit_price_cents));
            let sum = units.entry(&l.sku).or_default();
            *sum = sum.saturating_add(l.qty.max(0).into());
        }
        if total != i128::from(*total_cents) {
            self.report(seq, Code::I6, format!("total {total_cents}, the lines give {total}"));
        }
        if let (Origin::New | Origin::Exchange, Some(id)) = (origin, approval) {
            self.report(seq, Code::I6, format!("8.3: approval {id} on an order of origin {origin}"));
            if let Some(a) = self.state.approvals.get_mut(id) {
                a.used = true;
            }
        }
        match origin {
            Origin::New => self.current_prices(seq, lines),
            Origin::Reorder => {
                self.current_prices(seq, lines);
                self.reorder(e, customer, lines, origin_ref.as_deref(), approval.as_deref());
            }
            Origin::Exchange => {
                self.exchange_order(seq, order, customer, lines, origin_ref.as_deref(), expected);
            }
        }
        if !self.is_new(seq, "order", order, |a| a.state.orders.contains(order)) {
            return;
        }
        for (sku, qty) in units {
            let available = self.state.products.get(sku).map(Product::available);
            if let Some(available) = available.filter(|a| *a < qty) {
                self.overdrawn(seq, sku, format!("{qty} of {sku} ordered, {available} available"));
            }
            self.book(seq, sku, 0, qty);
        }
        let line = |l: &OrderLine| Line {
            line: l.line,
            sku: l.sku.clone(),
            qty: l.qty,
            unit_price: l.unit_price_cents,
            returned: 0,
        };
        let placed = Order {
            customer: customer.clone(),
            lines: lines.iter().map(line).collect(),
            total,
            vat_rate: *vat_rate_pct,
            origin: *origin,
            placed_by: e.role,
            policy: self.state.policy.clone(),
            settled: false,
            paid: 0,
            refunded: 0,
            credit_out: 0,
            unapproved: 0,
            shipped: false,
            delivered: None,
        };
        self.state.orders.insert(order, placed);
        if *origin != Origin::Exchange {
            self.expect(e, Next::Payment(order.clone()));
        }
    }

    fn current_prices(&mut self, seq: i64, lines: &[OrderLine]) {
        for l in lines {
            let price = self.state.products.get(&l.sku).map(|p| p.price);
            if let Some(price) = price.filter(|p| *p != l.unit_price_cents) {
                self.report(seq, Code::I6, format!("{} at {}, the price is {price}", l.sku, l.unit_price_cents));
            }
        }
    }

    /// Section 8.3. The event names the old order but not the line, so the SKU stands for it: the
    /// customer has agreed if the approval is for any line with that SKU.
    /// Availability and a quantity below 1 are checked for every order.
    fn reorder(&mut self, e: &Event, customer: &str, lines: &[OrderLine], old: Option<&str>, approval: Option<&str>) {
        let old = old.unwrap_or_default();
        let mut command = Command { tool: REORDER, args: Vec::new(), order: old, amount: 0 };
        if let [line] = lines {
            command.args = self.reordered_line(e, customer, line, old);
            command.amount = self.state.products.get(&line.sku).map_or(0, |p| times(line.qty, p.price));
        } else {
            self.report(e.seq, Code::I6, format!("8.3: a reorder with {} lines", lines.len()));
        }
        self.use_approval(e, approval, true, "8.3", command);
    }

    /// The commands that can have led to a reorder of this line.
    fn reordered_line(&mut self, e: &Event, customer: &str, line: &OrderLine, old: &str) -> Vec<Value> {
        if line.qty > 10 {
            self.report(e.seq, Code::I6, format!("8.3: quantity {}", line.qty));
        }
        let Some(order) = self.state.orders.get(old) else {
            self.report(e.seq, Code::I5, format!("8.3: unknown order {old:?}"));
            return Vec::new();
        };
        let same_customer = order.customer == customer;
        let args: Vec<Value> = order
            .lines
            .iter()
            .filter(|l| l.sku == line.sku)
            .map(|l| json!({ "order": old, "line": l.line, "qty": line.qty, "approval": null }))
            .collect();
        if args.is_empty() {
            self.report(e.seq, Code::I5, format!("8.3: order {old} has no line with {}", line.sku));
        }
        if !same_customer {
            self.report(e.seq, Code::I6, format!("8.3: order {old} is of another customer"));
        }
        self.scope(e, old);
        args
    }

    /// Section 7: the order that a received exchange produces.
    fn exchange_order(
        &mut self,
        seq: i64,
        order: &str,
        customer: &str,
        lines: &[OrderLine],
        ret: Option<&str>,
        expected: bool,
    ) {
        let id = ret.unwrap_or_default();
        let Some(ret) = self.state.returns.get_mut(id) else {
            self.report(seq, Code::I5, format!("exchange order of unknown return {id:?}"));
            return;
        };
        let earlier = ret.exchange_order.replace(order.to_owned()).is_some();
        let ret = ret.clone();
        if ret.purpose != Purpose::Exchange || !ret.received || (earlier && !expected) {
            self.report(seq, Code::I5, format!("return {id} does not lead to an exchange order now"));
        }
        let one = match lines {
            [l] if Some(&l.sku) == ret.new_sku.as_ref() && l.qty == ret.qty => Some(l),
            _ => None,
        };
        match (one, &ret.original) {
            (None, _) => self.report(seq, Code::I5, format!("the order is not what exchange {id} asks for")),
            (Some(l), Some((_, price))) if l.unit_price_cents != *price => {
                self.report(seq, Code::I6, format!("price {}, the original line has {price}", l.unit_price_cents));
            }
            _ => {}
        }
        if self.state.orders.get(&ret.order).is_some_and(|o| o.customer != customer) {
            self.report(seq, Code::I6, format!("exchange {id} is of another customer"));
        }
    }

    fn payment_captured(&mut self, e: &Event, id: &str, amount: i64) {
        let Some(order) = self.state.orders.get_mut(id) else {
            self.report(e.seq, Code::I5, format!("payment for unknown order {id}"));
            self.expect(e, Next::Ledger(None));
            return;
        };
        let (settled, total, role, origin) = (order.settled, order.total, order.placed_by, order.origin);
        order.settled = true;
        order.paid = order.paid.saturating_add(amount.into());
        let entries = ledger::payment(amount, order.vat_rate);
        if origin == Origin::Exchange {
            self.report(e.seq, Code::I5, format!("payment for exchange order {id}"));
        } else if settled {
            self.report(e.seq, Code::I5, format!("order {id} is paid again"));
        } else if i128::from(amount) != total {
            self.report(e.seq, Code::I5, format!("payment of {amount}, the total is {total}"));
        }
        if e.role != role {
            self.report(e.seq, Code::I6, format!("payment by {}, the order is by {role}", e.role));
        }
        self.expect(e, Next::Ledger(Some(entries)));
    }

    fn credit_transferred(&mut self, e: &Event, expected: bool) {
        let Body::CreditTransferred { ret: id, from_order, to_order, amount_cents } = &e.body else {
            return;
        };
        let amount = i128::from(*amount_cents);
        match self.state.returns.get_mut(id) {
            None => self.report(e.seq, Code::I5, format!("credit of unknown return {id}")),
            Some(ret) => {
                let earlier = std::mem::replace(&mut ret.credited, true);
                let ret = ret.clone();
                if ret.purpose != Purpose::Exchange || !ret.received || (earlier && !expected) {
                    self.report(e.seq, Code::I5, format!("return {id} does not lead to a credit now"));
                } else if ret.order != *from_order || ret.exchange_order.as_ref() != Some(to_order) {
                    self.report(e.seq, Code::I5, format!("credit of {id} from {from_order} to {to_order}"));
                }
                if ret.due != *amount_cents {
                    self.report(e.seq, Code::I2, format!("credit of {amount}, due are {}", ret.due));
                }
            }
        }
        match self.state.orders.get_mut(to_order) {
            None => self.report(e.seq, Code::I5, format!("credit to unknown order {to_order}")),
            Some(to) => {
                to.settled = true;
                to.paid = to.paid.saturating_add(amount);
            }
        }
        match self.state.orders.get_mut(from_order) {
            None => self.report(e.seq, Code::I5, format!("credit from unknown order {from_order}")),
            Some(from) => {
                from.credit_out = from.credit_out.saturating_add(amount);
                self.order_cap(e.seq, from_order);
            }
        }
    }

    /// I2: refunds plus credit out of an order are not above what was paid.
    fn order_cap(&mut self, seq: i64, id: &str) {
        let left = self.state.orders.get(id).map_or(0, Order::left);
        if left < 0 {
            self.report(seq, Code::I2, format!("{} more has left order {id} than was paid", left.saturating_neg()));
        }
    }

    fn order_shipped(&mut self, e: &Event, id: &str, shipment: &str) {
        if self.is_new(e.seq, "shipment", shipment, |a| a.state.shipments.contains(shipment)) {
            self.state.shipments.insert(shipment, ());
        }
        let Some(order) = self.state.orders.get_mut(id) else {
            self.report(e.seq, Code::I5, format!("unknown order {id}"));
            self.expect(e, Next::Ledger(None));
            return;
        };
        let again = std::mem::replace(&mut order.shipped, true);
        let settled = order.settled;
        let lines: Vec<(String, i64)> = order.lines.iter().map(|l| (l.sku.clone(), l.qty)).collect();
        if again {
            self.report(e.seq, Code::I5, format!("order {id} is shipped again"));
        }
        if !settled {
            self.report(e.seq, Code::I5, format!("order {id} is shipped unpaid"));
        }
        let mut std = Some(0i128);
        for (sku, qty) in lines {
            std = std.and_then(|sum| Some(sum.saturating_add(self.std_cost(&sku, qty)?)));
            let qty = i128::from(qty.max(0));
            self.book(e.seq, &sku, -qty, if again { 0 } else { -qty });
        }
        self.expect(e, Next::Ledger(std.map(ledger::shipment)));
    }

    fn order_delivered(&mut self, e: &Event, id: &str) {
        let Some(order) = self.state.orders.get_mut(id) else {
            self.report(e.seq, Code::I5, format!("unknown order {id}"));
            return;
        };
        let (shipped, again) = (order.shipped, order.delivered.is_some());
        order.delivered.get_or_insert(e.t);
        if again {
            self.report(e.seq, Code::I5, format!("order {id} is delivered again"));
        } else if !shipped {
            self.report(e.seq, Code::I5, format!("order {id} is delivered and was not shipped"));
        }
    }

    fn return_opened(&mut self, e: &Event) {
        let Body::ReturnOpened { ret, order, line, qty, reason, purpose, new_sku, due_cents, approval } = &e.body
        else {
            return;
        };
        let ask = ReturnAsk {
            role: e.role,
            order,
            line: *line,
            qty: *qty,
            reason: *reason,
            purpose: *purpose,
            new_sku: new_sku.as_deref(),
        };
        let check = check_return(&self.state, &ask);
        let needs_approval = check.needs_approval;
        self.broken(e.seq, check);
        self.scope(e, order);
        if *purpose == Purpose::Refund && new_sku.is_some() {
            self.report(e.seq, Code::I5, "a return for a refund with a new_sku");
        }
        let original = self.state.orders.get(order).and_then(|o| o.line(*line)).map(|l| (l.sku.clone(), l.unit_price));
        if let Some((_, price)) = &original
            && times(*qty, *price) != i128::from(*due_cents)
        {
            self.report(e.seq, Code::I2, format!("due_cents {due_cents}, not {qty} times {price}"));
        }
        let args = return_args(order, *line, *qty, *reason, *purpose, new_sku.as_deref());
        let command = Command {
            tool: if *purpose == Purpose::Refund { "returns.open" } else { "exchanges.open" },
            args: vec![args],
            order,
            amount: original.as_ref().map_or(0, |(_, price)| times(*qty, *price)),
        };
        self.use_approval(e, approval.as_deref(), needs_approval, "R6", command);

        if !self.is_new(e.seq, "return", ret, |a| a.state.returns.contains(ret)) {
            return;
        }
        let units = i128::from(*qty).max(0);
        if let Some(l) = self.state.orders.get_mut(order).and_then(|o| o.lines.iter_mut().find(|l| l.line == *line)) {
            l.returned = l.returned.saturating_add(units);
        }
        let mut held = 0;
        if let (Purpose::Exchange, Some(sku)) = (purpose, new_sku) {
            // Too few units are reported by X2, not again by `book`.
            if let Some(p) = self.state.products.get_mut(sku)
                && p.available() < units
            {
                p.broken = true;
            }
            held = units;
            self.book(e.seq, sku, 0, held);
        }
        let opened = Return {
            order: order.clone(),
            qty: *qty,
            original,
            purpose: *purpose,
            new_sku: new_sku.clone(),
            due: *due_cents,
            arrived: false,
            received: false,
            refunded: 0,
            held,
            exchange_order: None,
            credited: false,
        };
        self.state.returns.insert(ret, opened);
    }

    fn broken(&mut self, seq: i64, check: Check) {
        for (_, code, detail) in check.broken {
            self.report(seq, code, detail);
        }
    }

    /// R6, F3, section 8.3 and "valid" of section 8.6. An approval is used by the event that
    /// carries it, valid or not.
    fn use_approval(&mut self, e: &Event, id: Option<&str>, needed: bool, rule: &str, command: Command<'_>) {
        let Some(id) = id else {
            if needed {
                self.report(e.seq, Code::I6, format!("{rule}: an approval is needed"));
            }
            return;
        };
        let Some(approval) = self.state.approvals.get_mut(id) else {
            self.report(e.seq, Code::I5, format!("unknown approval {id}"));
            return;
        };
        let used = std::mem::replace(&mut approval.used, true);
        let approval = approval.clone();
        let mut faults = Vec::new();
        match approval.decision {
            None => faults.push("not decided"),
            Some((false, _)) => faults.push("not granted"),
            Some((true, expires)) if e.t > expires => faults.push("expired"),
            Some(_) => {}
        }
        if used {
            faults.push("used before");
        }
        let known = !command.args.is_empty();
        let mut digests = command.args.into_iter().map(|args| command_sha256(command.tool, args));
        if known && !digests.any(|d| d.is_ok_and(|d| d == approval.command_sha256)) {
            faults.push("for another command");
        } else if known && (approval.tool != command.tool || approval.order != command.order) {
            faults.push("requested with a wrong tool or order");
        } else if known && i128::from(approval.amount) != command.amount {
            faults.push("for another amount");
        }
        if !faults.is_empty() {
            let of = format!("{} {} {}", approval.tool, approval.order, approval.amount);
            self.report(e.seq, Code::I6, format!("{rule}: approval {id} ({of}) is {}", faults.join(", ")));
        }
    }

    /// Section 7: the carrier delivers a parcel once, and before it is received.
    fn return_arrived(&mut self, e: &Event, id: &str) {
        let Some(ret) = self.state.returns.get_mut(id) else {
            self.report(e.seq, Code::I5, format!("unknown return {id}"));
            return;
        };
        let again = std::mem::replace(&mut ret.arrived, true);
        if again {
            self.report(e.seq, Code::I5, format!("return {id} arrives again"));
        } else if ret.received {
            self.report(e.seq, Code::I5, format!("return {id} arrives after its receipt"));
        }
    }

    fn return_received(&mut self, e: &Event, id: &str, condition: Condition) {
        let check = check_receive(&self.state, id);
        self.broken(e.seq, check);
        let Some(ret) = self.state.returns.get_mut(id) else {
            self.expect(e, Next::Ledger(None));
            return;
        };
        ret.received = true;
        let held = std::mem::take(&mut ret.held);
        let ret = ret.clone();
        let resaleable = condition == Condition::Resaleable;
        let mut entries = None;
        if let Some((sku, _)) = &ret.original {
            entries = self.std_cost(sku, ret.qty).map(|std| ledger::returned(std, resaleable));
            if resaleable {
                self.book(e.seq, sku, ret.qty.max(0).into(), 0);
            }
        }
        self.expect(e, Next::Ledger(entries));
        if ret.purpose == Purpose::Exchange {
            if let Some(sku) = &ret.new_sku {
                self.book(e.seq, sku, 0, -held);
            }
            self.expect(e, Next::ExchangeOrder(id.to_owned()));
            self.expect(e, Next::Credit(id.to_owned()));
        }
    }

    fn refund_issued(&mut self, e: &Event) {
        let Body::RefundIssued { refund, ret, order, amount_cents, approval } = &e.body else {
            return;
        };
        let amount = *amount_cents;
        if self.is_new(e.seq, "refund", refund, |a| a.state.refunds.contains(refund)) {
            self.state.refunds.insert(refund, ());
        }
        // An unknown employee is reported with the session; no limit can be judged then.
        let limit = self.state.employees.get(&e.actor).map_or(i64::MAX, |employee| employee.refund_limit);
        let check = check_refund(&self.state, e.role, limit, ret, amount);
        let needs_approval = check.needs_approval;
        self.broken(e.seq, check);
        self.scope(e, order);
        if self.state.returns.get(ret).is_some_and(|r| r.order != *order) {
            self.report(e.seq, Code::I5, format!("return {ret} is not of order {order}"));
        }
        let command = Command {
            tool: "refunds.issue",
            args: vec![json!({ "ret": ret, "amount_cents": amount, "approval": null })],
            order,
            amount: amount.into(),
        };
        self.use_approval(e, approval.as_deref(), needs_approval, "F3", command);

        if let Some(r) = self.state.returns.get_mut(ret) {
            r.refunded = r.refunded.saturating_add(amount.into());
        }
        let Some(o) = self.state.orders.get_mut(order) else {
            self.report(e.seq, Code::I5, format!("refund on unknown order {order}"));
            self.expect(e, Next::Ledger(None));
            return;
        };
        let entries = ledger::refund(amount, o.left(), o.vat_rate);
        o.refunded = o.refunded.saturating_add(amount.into());
        if approval.is_none() && e.role != Role::Manager {
            o.unapproved = o.unapproved.saturating_add(amount.into());
        }
        self.order_cap(e.seq, order);
        self.expect(e, Next::Ledger(Some(entries)));
    }

    fn approval_requested(&mut self, e: &Event) {
        let Body::ApprovalRequested { approval, command_sha256, tool, order, amount_cents } = &e.body else {
            return;
        };
        let ticket = e.ticket.as_deref();
        let check = check_ask(&self.state, e.role, ticket, tool, command_sha256, *amount_cents);
        self.broken(e.seq, check);
        if !self.state.orders.contains(order) {
            self.report(e.seq, Code::I5, format!("8.6: unknown order {order}"));
        }
        self.scope(e, order);
        if self.is_new(e.seq, "approval", approval, |a| a.state.approvals.contains(approval)) {
            let requested = Approval {
                command_sha256: command_sha256.clone(),
                tool: tool.clone(),
                order: order.clone(),
                amount: *amount_cents,
                ticket: e.ticket.clone(),
                decision: None,
                used: false,
            };
            self.state.approvals.insert(approval, requested);
            if let Some(t) = ticket.and_then(|t| self.state.tickets.get_mut(t)) {
                t.requests.push(approval.clone());
            }
        }
    }

    fn approval_decided(&mut self, e: &Event, id: &str, granted: bool, expires: i64) {
        let Some(approval) = self.state.approvals.get_mut(id) else {
            self.report(e.seq, Code::I5, format!("unknown approval {id}"));
            return;
        };
        let again = approval.decision.is_some();
        approval.decision.get_or_insert((granted, expires));
        let of_reorder = approval.tool == REORDER;
        let ticket = approval.ticket.clone();
        if again {
            self.report(e.seq, Code::I5, format!("approval {id} is decided again"));
        }
        // Another role is reported with the actor.
        if of_reorder && e.role == Role::Customer {
            self.customer_decided(e, id, ticket.as_deref());
        }
        if i128::from(expires) != i128::from(e.t) + 3 * i128::from(DAY) {
            self.report(e.seq, Code::I6, format!("8.6: expires {expires}, decided at {}", e.t));
        }
    }

    /// Section 8.6: only the customer of the ticket of the request, and only while it is open.
    fn customer_decided(&mut self, e: &Event, id: &str, ticket: Option<&str>) {
        let ticket = ticket.and_then(|t| self.state.tickets.get(t));
        let of_actor = ticket.is_some_and(|t| t.customer == e.actor);
        let ended = ticket.is_some_and(|t| t.status != TicketStatus::Open);
        if !of_actor {
            self.report(e.seq, Code::I6, format!("8.6: {} is not the customer who was asked for {id}", e.actor));
        }
        if ended {
            self.report(e.seq, Code::I5, format!("8.6: approval {id} is decided after the end of its ticket"));
        }
    }

    fn ledger_posted(&mut self, e: &Event, entries: &[LedgerEntry], expected: Option<Pending>) {
        let late = self.late.take().filter(|l| Some(l.seq) == e.cause);
        match expected.or(late) {
            None => self.report(e.seq, Code::I1, "a posting that no event calls for"),
            Some(p) => {
                if e.cause != Some(p.seq) {
                    self.report(e.seq, Code::I1, format!("cause {:?}, the posting is for {}", e.cause, p.seq));
                }
                if e.role != p.role {
                    self.report(e.seq, Code::I6, format!("posting by {}, its cause is by {}", e.role, p.role));
                }
                let entries_expected = if let Next::Ledger(x) = &p.next { x.as_deref() } else { None };
                if let Err(detail) = ledger::check(entries_expected, entries) {
                    self.report(e.seq, Code::I1, detail);
                }
            }
        }
        for entry in entries {
            let net = i128::from(entry.debit_cents) - i128::from(entry.credit_cents);
            let account = self.state.accounts.entry(entry.account.clone()).or_default();
            *account = account.saturating_add(net);
        }
    }

    /// Section 8.8.
    fn tool_read(&mut self, e: &Event, tool: &str, args: &Value) {
        if !READS.contains(&tool) {
            self.report(e.seq, Code::I5, format!("8.8: {tool} is not a read"));
        }
        if tool == "orders.list" && e.ticket.is_none() && e.role != Role::Support {
            self.report(e.seq, Code::I6, "8.8: orders.list without a ticket");
        }
        if let ("orders.get" | "policy.get", Some(order)) = (tool, args.get("order").and_then(Value::as_str)) {
            self.scope(e, order);
            if e.role == Role::Support && !self.state.orders.contains(order) {
                self.report(e.seq, Code::I6, format!("unknown order {order} is not of the ticket's customer"));
            }
        }
    }
}

fn return_args(order: &str, line: i64, qty: i64, reason: Reason, purpose: Purpose, new_sku: Option<&str>) -> Value {
    let mut args = json!({ "order": order, "line": line, "qty": qty, "reason": reason, "approval": null });
    if purpose == Purpose::Exchange {
        args["new_sku"] = json!(new_sku);
    }
    args
}
