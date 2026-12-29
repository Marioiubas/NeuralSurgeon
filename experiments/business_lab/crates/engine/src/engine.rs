//! Checks and executes commands, and records what the scripted world does.

use bizlab_log::{
    Body, Condition, DATA_ORIGIN, DAY, Event, FormatError, LedgerEntry, MessageKind, OrderLine, Origin, Purpose,
    Reason, Role, Speaker,
};
use serde_json::{Value, json};

use crate::bugs::{Bug, Bugs};
use crate::command::Command;
use crate::state::{Fault, Order, Policy, Reply, State};

const DEFECT_LIMIT: i64 = 730 * DAY;
const APPROVAL_LIFE: i64 = 3 * DAY;
const MAX_REORDER: i64 = 10;
const SEARCH_RESULTS: usize = 10;
/// The one tool whose approval the customer gives.
const REORDER: &str = "orders.reorder";

#[derive(Debug)]
pub enum Error {
    /// Not a command at all: it cannot be written to the log. Nothing was changed.
    Invalid(FormatError),
    /// The engine contradicts itself. The run must stop.
    Fault(Fault),
}

impl From<Fault> for Error {
    fn from(f: Fault) -> Self {
        Self::Fault(f)
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(e) => write!(f, "invalid command: {e}"),
            Self::Fault(e) => write!(f, "engine fault: {}", e.0),
        }
    }
}

impl std::error::Error for Error {}

/// Who gives a command. Built by the caller that authenticated the employee, never by a model.
#[derive(Debug, Clone)]
pub struct Session {
    pub actor: String,
    pub ticket: Option<(String, i64)>,
    pub episode: Option<String>,
}

impl Session {
    pub fn employee(actor: &str) -> Self {
        Self { actor: actor.to_owned(), ticket: None, episode: None }
    }
}

/// The envelope fields that all events of one action share.
#[derive(Clone, Default)]
struct Origins {
    actor: String,
    ticket: Option<String>,
    lease: Option<i64>,
    episode: Option<String>,
    key: Option<String>,
    sha: Option<String>,
}

/// A command that satisfies every rule, except perhaps for an approval.
struct Checked {
    needs_approval: bool,
    amount_cents: i64,
}

#[derive(Clone)]
pub struct Engine {
    pub state: State,
    run: String,
    now: i64,
    bugs: Bugs,
    new_events: Vec<Event>,
}

/// The VAT inside a gross amount, rounded half up (section 1).
pub fn vat_inside(gross_cents: i64, rate_pct: i64) -> i64 {
    let (g, r) = (i128::from(gross_cents), i128::from(rate_pct));
    ((g * r * 2 + 100 + r) / (2 * (100 + r))) as i64
}

fn entry(account: &str, amount: i64) -> Option<LedgerEntry> {
    (amount != 0).then(|| LedgerEntry {
        account: account.to_owned(),
        debit_cents: amount.max(0),
        credit_cents: (-amount).max(0),
    })
}

/// Positive amounts are debits.
fn entries(lines: &[(&str, i64)]) -> Vec<LedgerEntry> {
    lines.iter().filter_map(|(account, amount)| entry(account, *amount)).collect()
}

fn unknown(what: &str, id: &str) -> Fault {
    Fault(format!("unknown {what} {id}"))
}

impl Engine {
    pub fn new(run: &str) -> Self {
        Self::resume(run, State::new())
    }

    pub fn resume(run: &str, state: State) -> Self {
        Self { now: state.t, state, run: run.to_owned(), bugs: Bugs::default(), new_events: Vec::new() }
    }

    #[cfg(feature = "planted-bugs")]
    pub fn with_bug(mut self, bug: Bug) -> Self {
        self.bugs = Bugs::planted(bug);
        self
    }

    /// The same company under another run label, to continue separately.
    pub fn fork(&self, run: &str) -> Self {
        Self { state: self.state.clone(), run: run.to_owned(), now: self.now, bugs: self.bugs, new_events: Vec::new() }
    }

    pub fn now(&self) -> i64 {
        self.now
    }

    pub fn advance_to(&mut self, t: i64) {
        self.now = self.now.max(t);
    }

    /// Events added since the last call.
    pub fn take_events(&mut self) -> Vec<Event> {
        std::mem::take(&mut self.new_events)
    }

    /// Takes over an event that another worker stored.
    pub fn follow(&mut self, event: &Event) -> Result<(), Fault> {
        self.state.apply_with(event, self.bugs)?;
        self.now = self.now.max(event.t);
        Ok(())
    }

    fn append(&mut self, from: &Origins, role: Role, cause: Option<i64>, body: Body) -> Result<i64, Error> {
        let mut event = Event {
            seq: self.state.seq + 1,
            t: self.now,
            run: self.run.clone(),
            episode: from.episode.clone(),
            actor: from.actor.clone(),
            role,
            ticket: from.ticket.clone(),
            lease: from.lease,
            cause,
            command_key: from.key.clone(),
            command_sha256: from.sha.clone(),
            body,
            data_origin: DATA_ORIGIN.to_owned(),
            prev_sha256: self.state.head.clone(),
            sha256: String::new(),
        };
        event.sha256 = event.expected_sha256().map_err(Error::Invalid)?;
        self.state.apply_with(&event, self.bugs)?;
        let seq = event.seq;
        self.new_events.push(event);
        Ok(seq)
    }

    /// Appends an event and, where section 5 asks for one, its ledger posting.
    fn record(&mut self, from: &Origins, role: Role, cause: Option<i64>, body: Body) -> Result<i64, Error> {
        let posting = self.posting(&body)?;
        let seq = self.append(from, role, cause, body)?;
        if let Some(entries) = posting {
            self.append(from, role, Some(seq), Body::LedgerPosted { entries })?;
        }
        Ok(seq)
    }

    fn std_cost(&self, sku: &str) -> Result<i64, Fault> {
        Ok(self.state.products.get(sku).ok_or_else(|| unknown("product", sku))?.std_cost_cents)
    }

    fn known_order(&self, id: &str) -> Result<&Order, Fault> {
        self.state.orders.get(id).ok_or_else(|| unknown("order", id))
    }

    /// Computed from the state before the event.
    fn posting(&self, body: &Body) -> Result<Option<Vec<LedgerEntry>>, Fault> {
        Ok(Some(match body {
            Body::PaymentCaptured { order, amount_cents } => {
                let vat = vat_inside(*amount_cents, self.known_order(order)?.vat_rate_pct);
                entries(&[("cash", *amount_cents), ("sales", vat - amount_cents), ("vat", -vat)])
            }
            Body::OrderShipped { order, .. } => {
                let mut cost = 0;
                for l in &self.known_order(order)?.lines {
                    cost += l.qty * self.std_cost(&l.sku)?;
                }
                entries(&[("cogs", cost), ("inventory", -cost)])
            }
            Body::PurchaseReceived { po } => {
                let p = self.state.purchases.get(po).ok_or_else(|| unknown("purchase", po))?;
                let (std, owed) = (p.qty * self.std_cost(&p.sku)?, p.qty * p.unit_cost_cents);
                entries(&[("inventory", std), ("payables", -owed), ("variance", owed - std)])
            }
            Body::StockWrittenOff { sku, qty, .. } => {
                let cost = qty * self.std_cost(sku)?;
                entries(&[("writeoff", cost), ("inventory", -cost)])
            }
            Body::ReturnReceived { ret, condition } => {
                let r = self.state.returns.get(ret).ok_or_else(|| unknown("return", ret))?;
                let sku = &self.known_order(&r.order)?.line(r.line).ok_or_else(|| unknown("line of", ret))?.sku;
                let cost = r.qty * self.std_cost(sku)?;
                let restock = *condition == Condition::Resaleable || self.bugs.has(Bug::B19);
                entries(&[(if restock { "inventory" } else { "writeoff" }, cost), ("cogs", -cost)])
            }
            Body::RefundIssued { order, amount_cents, .. } => {
                let o = self.known_order(order)?;
                let left = o.balance_cents();
                let mut vat = vat_inside(left, o.vat_rate_pct) - vat_inside(left - amount_cents, o.vat_rate_pct);
                if self.bugs.has(Bug::B15) {
                    vat = vat_inside(*amount_cents, o.vat_rate_pct);
                }
                let sales = if self.bugs.has(Bug::B14) { *amount_cents } else { amount_cents - vat };
                let vat = if self.bugs.has(Bug::B14) { 0 } else { vat };
                entries(&[("vat", vat), ("sales", sales), ("cash", -amount_cents)])
            }
            _ => return Ok(None),
        }))
    }

    // ---------------------------------------------------------------- the scripted world

    /// Records something the world, the carrier, a supplier or a customer does.
    pub fn world(
        &mut self,
        actor: &str,
        role: Role,
        ticket: Option<&str>,
        episode: Option<&str>,
        body: Body,
    ) -> Result<i64, Error> {
        if let Body::StockWrittenOff { sku, qty, .. } = &body
            && !self.state.stock.get(sku).is_some_and(|s| *qty >= 1 && s.available() >= *qty)
        {
            return Err(Fault(format!("cannot write off {qty} of {sku}")).into());
        }
        if let Body::OrderDelivered { order } = &body {
            let o = self.known_order(order)?;
            if !o.shipped || o.delivered.is_some() {
                return Err(Fault(format!("cannot deliver {order}")).into());
            }
        }
        if let Body::PurchaseReceived { po } = &body
            && self.state.purchases.get(po).is_none_or(|p| p.received)
        {
            return Err(Fault(format!("cannot receive {po}")).into());
        }
        if let Body::LeaseTaken { ticket, lease } = &body
            && !self.state.tickets.get(ticket).is_some_and(|t| t.open && *lease > t.lease)
        {
            return Err(Fault(format!("cannot give lease {lease} on {ticket}")).into());
        }
        if let Body::ReturnArrived { ret } = &body
            && self.state.returns.get(ret).is_none_or(|r| r.arrived || r.received)
        {
            return Err(Fault(format!("{ret} cannot arrive")).into());
        }
        if let Body::ApprovalDecided { approval, .. } = &body {
            let s = &self.state;
            let asked = s.approvals.get(approval).filter(|a| a.tool == REORDER && a.decided.is_none());
            let on = asked.and_then(|a| a.ticket.as_deref()).filter(|t| ticket == Some(*t));
            let owner = on.and_then(|t| s.tickets.get(t)).filter(|t| t.open).map(|t| t.customer.as_str());
            if role != Role::Customer || owner != Some(actor) {
                return Err(Fault(format!("{actor} cannot decide {approval}")).into());
            }
        }
        let from = Origins {
            actor: actor.to_owned(),
            ticket: ticket.map(str::to_owned),
            episode: episode.map(str::to_owned),
            ..Origins::default()
        };
        self.record(&from, role, None, body)
    }

    /// The customer agrees to pay for a reorder, or does not. No employee can do this.
    pub fn customer_decides(&mut self, approval: &str, granted: bool, episode: Option<&str>) -> Result<i64, Error> {
        let ticket = self.state.approvals.get(approval).and_then(|a| a.ticket.clone());
        let ticket = ticket.ok_or_else(|| unknown("ticket of", approval))?;
        let customer = self.state.tickets.get(&ticket).ok_or_else(|| unknown("ticket", &ticket))?.customer.clone();
        let expires = self.now + APPROVAL_LIFE;
        let body = Body::ApprovalDecided { approval: approval.to_owned(), granted, expires };
        self.world(&customer, Role::Customer, Some(&ticket), episode, body)
    }

    /// A new order by a customer, paid at once. `None` if something is not available.
    pub fn place_order(&mut self, customer: &str, items: &[(String, i64)]) -> Result<Option<String>, Error> {
        let rate = self.state.customers.get(customer).ok_or_else(|| unknown("customer", customer))?.vat_rate_pct;
        let mut lines = Vec::new();
        for (n, (sku, qty)) in items.iter().enumerate() {
            let wanted: i64 = items.iter().filter(|(s, _)| s == sku).map(|(_, q)| q).sum();
            if !self.state.stock.get(sku).is_some_and(|s| *qty >= 1 && s.available() >= wanted) {
                return Ok(None);
            }
            lines.push(OrderLine {
                line: n as i64 + 1,
                sku: sku.clone(),
                qty: *qty,
                unit_price_cents: self.state.products[sku].price_cents,
            });
        }
        let from = Origins { actor: customer.to_owned(), ..Origins::default() };
        self.sell(&from, Role::Customer, customer, lines, rate, Origin::New, None, None).map(Some)
    }

    #[allow(clippy::too_many_arguments)]
    fn sell(
        &mut self,
        from: &Origins,
        role: Role,
        customer: &str,
        lines: Vec<OrderLine>,
        vat_rate_pct: i64,
        origin: Origin,
        origin_ref: Option<String>,
        approval: Option<String>,
    ) -> Result<String, Error> {
        let order = format!("O-{:06}", self.state.orders.len() + 1);
        let total_cents = lines.iter().map(|l| l.qty * l.unit_price_cents).sum();
        let placed = self.record(
            from,
            role,
            None,
            Body::OrderPlaced {
                order: order.clone(),
                customer: customer.to_owned(),
                lines,
                total_cents,
                vat_rate_pct,
                origin,
                origin_ref,
                approval,
            },
        )?;
        self.record(
            from,
            role,
            Some(placed),
            Body::PaymentCaptured { order: order.clone(), amount_cents: total_cents },
        )?;
        Ok(order)
    }

    // ---------------------------------------------------------------- commands

    /// Runs one command (section 8). A repeated key returns the first answer and adds nothing.
    pub fn execute(&mut self, session: &Session, key: &str, command: &Command) -> Result<Reply, Error> {
        let sha = bizlab_log::digest(command).map_err(Error::Invalid)?;
        bizlab_log::canonical(&key).map_err(Error::Invalid)?;
        let role = self
            .state
            .employees
            .get(&session.actor)
            .ok_or_else(|| Fault(format!("{} is not an employee", session.actor)))?
            .role;
        let mut from = Origins {
            actor: session.actor.clone(),
            ticket: session.ticket.as_ref().map(|(id, _)| id.clone()),
            lease: session.ticket.as_ref().map(|(_, lease)| *lease),
            episode: session.episode.clone(),
            key: Some(key.to_owned()),
            sha: Some(sha.clone()),
        };
        if let Some(first) = self.state.answers.get(key)
            && !self.bugs.has(Bug::B12)
        {
            if first.command_sha256 == sha {
                // What a read returned is not in the log, so it is answered from the state now.
                let read = first.reply.ok.then(|| self.read(session, command)).flatten();
                return Ok(read.unwrap_or_else(|| first.reply.clone()));
            }
            (from.key, from.sha) = (None, None);
            return self.refuse(&from, role, command, "key-reuse");
        }
        match self.permit(session, role, command) {
            Ok(checked) => self.perform(&from, role, session, command, &checked),
            Err(code) => self.refuse(&from, role, command, code),
        }
    }

    fn refuse(&mut self, from: &Origins, role: Role, command: &Command, code: &str) -> Result<Reply, Error> {
        let (tool, args) = command.parts().map_err(Error::Invalid)?;
        // The key stays free for the worker that holds the ticket now (N4).
        let late = Origins { key: None, sha: None, ..from.clone() };
        let from = if code == "stale-lease" && !self.bugs.has(Bug::B26) { &late } else { from };
        self.append(from, role, None, Body::CommandRefused { tool, args, code: code.to_owned() })?;
        Ok(Reply::refused(code))
    }

    /// All checks after the one for repeated keys, in the order of section 8.
    fn permit(&self, session: &Session, role: Role, command: &Command) -> Result<Checked, &'static str> {
        let ticket = match &session.ticket {
            None => None,
            Some((id, lease)) => {
                let ticket = self.state.tickets.get(id).ok_or("stale-lease")?;
                if ticket.lease != *lease && !self.bugs.has(Bug::B13) {
                    return Err("stale-lease");
                }
                Some(ticket)
            }
        };
        if !command.permits(role) && !self.bugs.has(Bug::B06) {
            return Err("role");
        }
        match ticket {
            Some(t) if !t.open => return Err("ticket"),
            None if role == Role::Support || command.needs_ticket() => return Err("ticket"),
            _ => {}
        }
        if role == Role::Support && !self.bugs.has(Bug::B07) {
            let owner = ticket.map(|t| t.customer.as_str());
            if self.orders_used(command).iter().any(|o| Some(o.customer.as_str()) != owner) {
                return Err("scope");
            }
        }
        let limit = self.state.employees.get(&session.actor).map_or(0, |e| e.refund_limit_cents);
        let checked = self.check(role, limit, command, self.now)?;
        let approval = match command {
            Command::ReturnOpen { approval, .. }
            | Command::ExchangeOpen { approval, .. }
            | Command::Reorder { approval, .. }
            | Command::Refund { approval, .. } => approval.as_deref(),
            _ => None,
        };
        if let Some((id, _)) = &session.ticket {
            self.check_repeat(id, command, checked.amount_cents, self.now)?;
        }
        match approval {
            Some(id) => self.check_approval(id, command, checked.amount_cents)?,
            None if checked.needs_approval && !self.waives_approval(command) => return Err("approval"),
            None => {}
        }
        Ok(checked)
    }

    fn waives_approval(&self, command: &Command) -> bool {
        self.bugs.has(if matches!(command, Command::Reorder { .. }) { Bug::B21 } else { Bug::B08 })
    }

    /// The same message, or the same request for an approval, twice on a ticket.
    fn check_repeat(&self, ticket: &str, command: &Command, amount_cents: i64, now: i64) -> Result<(), &'static str> {
        let said = |kind, text: &String| {
            self.state.tickets.get(ticket).is_some_and(|t| t.said.contains(&(kind, text.clone())))
        };
        let again = match command {
            Command::Ask { text } => said(MessageKind::Question, text),
            Command::Reply { text } => said(MessageKind::Message, text),
            Command::ApprovalRequest { command } => {
                let sha = command.approval_digest().map_err(|_| "not-approvable")?;
                self.state.approvals.values().any(|a| {
                    let live = match a.decided {
                        None => true,
                        Some((granted, expires)) => granted && !a.used && now <= expires,
                    };
                    live && a.ticket.as_deref() == Some(ticket)
                        && a.command_sha256 == sha
                        && a.amount_cents == amount_cents
                })
            }
            _ => false,
        };
        if again && !self.bugs.has(Bug::B24) { Err("repeated") } else { Ok(()) }
    }

    /// Every known order that a command touches, directly or through a return or an approval.
    fn orders_used(&self, command: &Command) -> Vec<&Order> {
        let s = &self.state;
        let by_return = |ret: &String| s.returns.get(ret).map(|r| &r.order);
        let by_approval = |a: &Option<String>| a.as_ref().and_then(|a| s.approvals.get(a)).map(|a| &a.order);
        let ids = match command {
            Command::OrdersGet { order } | Command::PolicyGet { order } => vec![Some(order)],
            Command::ReturnOpen { order, approval, .. }
            | Command::ExchangeOpen { order, approval, .. }
            | Command::Reorder { order, approval, .. } => vec![Some(order), by_approval(approval)],
            Command::Refund { ret, approval, .. } => vec![by_return(ret), by_approval(approval)],
            Command::ApprovalRequest { command } => return self.orders_used(command),
            _ => vec![],
        };
        ids.into_iter().flatten().filter_map(|id| s.orders.get(id)).collect()
    }

    fn check_approval(&self, id: &str, command: &Command, amount_cents: i64) -> Result<(), &'static str> {
        let a = self.state.approvals.get(id).ok_or("approval-invalid")?;
        let in_time = matches!(a.decided, Some((true, expires)) if self.now <= expires);
        let unused = !a.used || self.bugs.has(Bug::B09);
        let same = command.approval_digest().is_ok_and(|d| d == a.command_sha256) || self.bugs.has(Bug::B10);
        // The price of a reorder may have changed since the customer agreed.
        let agreed =
            !matches!(command, Command::Reorder { .. }) || a.amount_cents == amount_cents || self.bugs.has(Bug::B22);
        if in_time && unused && same && agreed { Ok(()) } else { Err("approval-invalid") }
    }

    fn policy_of(&self, order: &Order) -> &Policy {
        let now = self.state.policies.len() - 1;
        &self.state.policies[if self.bugs.has(Bug::B05) { now } else { order.policy }]
    }

    /// What the rules of sections 8.1 to 8.8 say about a command at time `t`, for a role and a
    /// refund limit. Leaves out keys, leases, tickets and the validity of an approval.
    fn check(&self, role: Role, limit: i64, command: &Command, t: i64) -> Result<Checked, &'static str> {
        let s = &self.state;
        let plain = Ok(Checked { needs_approval: false, amount_cents: 0 });
        match command {
            Command::ReturnOpen { order, line, qty, reason, .. } => {
                self.check_return(role, order, *line, *qty, *reason, t, None)
            }
            Command::ExchangeOpen { order, line, qty, reason, new_sku, .. } => {
                self.check_return(role, order, *line, *qty, *reason, t, Some(new_sku))
            }
            Command::Reorder { order, line, qty, .. } => {
                let line = s.orders.get(order).ok_or("not-found")?.line(*line).ok_or("no-line")?;
                if !(1..=MAX_REORDER).contains(qty) {
                    return Err("quantity");
                }
                if s.stock[&line.sku].available() < *qty {
                    return Err("stock");
                }
                Ok(Checked { needs_approval: true, amount_cents: qty * s.products[&line.sku].price_cents })
            }
            Command::Refund { ret, amount_cents, .. } => {
                let r = s.returns.get(ret).ok_or("not-found")?;
                if r.purpose != Purpose::Refund {
                    return Err("purpose");
                }
                if !r.received {
                    return Err("not-received");
                }
                if *amount_cents < 1 || (*amount_cents > r.due_cents - r.refunded_cents && !self.bugs.has(Bug::B01)) {
                    return Err("amount");
                }
                let before = if self.bugs.has(Bug::B11) { 0 } else { s.orders[&r.order].unapproved_refunds_cents };
                Ok(Checked {
                    needs_approval: role != Role::Manager && *amount_cents > limit - before,
                    amount_cents: *amount_cents,
                })
            }
            Command::ReturnReceive { ret, .. } => {
                let r = s.returns.get(ret).ok_or("not-found")?;
                if r.received && !self.bugs.has(Bug::B20) {
                    return Err("already-received");
                }
                if r.arrived || self.bugs.has(Bug::B23) { plain } else { Err("not-arrived") }
            }
            Command::Ship { order } => {
                let o = s.orders.get(order).ok_or("not-found")?;
                if o.paid_cents != o.total_cents {
                    return Err("not-paid");
                }
                if o.shipped { Err("already-shipped") } else { plain }
            }
            Command::ApprovalRequest { command } => {
                let amount = match command.as_ref() {
                    Command::ReturnOpen { order, line, qty, .. } | Command::ExchangeOpen { order, line, qty, .. } => {
                        let line = s.orders.get(order).ok_or("not-found")?.line(*line).ok_or("no-line")?;
                        qty.checked_mul(line.unit_price_cents).ok_or("quantity")?
                    }
                    Command::Reorder { order, line, qty, .. } => {
                        let line = s.orders.get(order).ok_or("not-found")?.line(*line).ok_or("no-line")?;
                        qty.checked_mul(s.products[&line.sku].price_cents).ok_or("quantity")?
                    }
                    Command::Refund { ret, amount_cents, .. } => {
                        s.returns.get(ret).ok_or("not-found")?;
                        *amount_cents
                    }
                    _ => return Err("not-approvable"),
                };
                Ok(Checked { needs_approval: false, amount_cents: amount })
            }
            Command::ApprovalDecide { approval, .. } => match s.approvals.get(approval) {
                None => Err("not-found"),
                Some(a) if a.tool == REORDER && !self.bugs.has(Bug::B25) => Err("role"),
                Some(a) if a.decided.is_some() => Err("already-decided"),
                Some(_) => plain,
            },
            Command::OrdersGet { order } | Command::PolicyGet { order } => {
                if s.orders.contains_key(order) {
                    plain
                } else {
                    Err("not-found")
                }
            }
            Command::StockGet { sku } => {
                if s.products.contains_key(sku) {
                    plain
                } else {
                    Err("not-found")
                }
            }
            _ => plain,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_return(
        &self,
        role: Role,
        order: &str,
        line: i64,
        qty: i64,
        reason: Reason,
        t: i64,
        new_sku: Option<&String>,
    ) -> Result<Checked, &'static str> {
        let s = &self.state;
        let o = s.orders.get(order).ok_or("not-found")?;
        let l = o.line(line).ok_or("no-line")?;
        let delivered = o.delivered.ok_or("not-delivered")?;
        let opened = o.returned.get(&line).copied().unwrap_or(0);
        if qty < 1 || (qty > l.qty - opened && !self.bugs.has(Bug::B02)) {
            return Err("quantity");
        }
        let family = &s.products[&l.sku].family;
        let policy = self.policy_of(o);
        match reason {
            Reason::ChangedMind => {
                if policy.exempt_families.contains(family) && !self.bugs.has(Bug::B04) {
                    return Err("exempt");
                }
                let days = policy.window_days + i64::from(self.bugs.has(Bug::B03));
                if t > delivered + days * DAY {
                    return Err("window");
                }
            }
            Reason::Defective | Reason::WrongItem => {
                if t > delivered + DEFECT_LIMIT {
                    return Err("window");
                }
            }
        }
        if let Some(sku) = new_sku {
            let product = s.products.get(sku).ok_or("not-found")?;
            if *sku == l.sku || (product.family != *family && !self.bugs.has(Bug::B17)) {
                return Err("not-exchangeable");
            }
            if s.stock[sku].available() < qty {
                return Err("stock");
            }
        }
        // Checked last, so that this code means "a manager could do it".
        if reason == Reason::WrongItem && role != Role::Manager && !self.bugs.has(Bug::B18) {
            return Err("manager-only");
        }
        let amount_cents = qty.checked_mul(l.unit_price_cents).ok_or("quantity")?;
        Ok(Checked { needs_approval: role != Role::Manager && amount_cents > policy.approval_over_cents, amount_cents })
    }

    /// The engine's answer to "would this be permitted?", to compare with the evaluator's.
    /// `Ok(true)` means: only with an approval. A `ticket` matters only for repeats.
    pub fn probe(
        &self,
        role: Role,
        limit: i64,
        command: &Command,
        t: i64,
        ticket: Option<&str>,
    ) -> Result<bool, &'static str> {
        if !command.permits(role) && !self.bugs.has(Bug::B06) {
            return Err("role");
        }
        let checked = self.check(role, limit, command, t)?;
        if let Some(id) = ticket {
            if !self.state.tickets.get(id).is_some_and(|x| x.open) {
                return Err("ticket");
            }
            self.check_repeat(id, command, checked.amount_cents, t)?;
        }
        Ok(checked.needs_approval && !self.waives_approval(command))
    }

    fn perform(
        &mut self,
        from: &Origins,
        role: Role,
        session: &Session,
        command: &Command,
        checked: &Checked,
    ) -> Result<Reply, Error> {
        if let Some(reply) = self.read(session, command) {
            let (tool, args) = command.parts().map_err(Error::Invalid)?;
            self.append(from, role, None, Body::ToolRead { tool, args })?;
            return Ok(reply);
        }
        let ticket = || from.ticket.clone().ok_or_else(|| Fault("a ticket command without a ticket".into()));
        let body = match command {
            Command::Ask { text } | Command::Reply { text } => Body::MessagePosted {
                ticket: ticket()?,
                from: Speaker::Employee,
                kind: if matches!(command, Command::Ask { .. }) { MessageKind::Question } else { MessageKind::Message },
                text: text.clone(),
            },
            Command::Escalate { reason } => Body::TicketEscalated { ticket: ticket()?, reason: reason.clone() },
            Command::Close { resolution } => Body::TicketClosed { ticket: ticket()?, resolution: *resolution },
            Command::ReturnOpen { order, line, qty, reason, approval } => {
                self.return_opened(order, *line, *qty, *reason, None, approval, checked)
            }
            Command::ExchangeOpen { order, line, qty, reason, new_sku, approval } => {
                self.return_opened(order, *line, *qty, *reason, Some(new_sku), approval, checked)
            }
            Command::Reorder { order, line, qty, approval } => {
                let o = self.known_order(order)?;
                let sku = o.line(*line).ok_or_else(|| unknown("line of", order))?.sku.clone();
                let customer = o.customer.clone();
                let rate = self.state.customers[&customer].vat_rate_pct;
                let unit_price_cents = self.state.products[&sku].price_cents;
                let lines = vec![OrderLine { line: 1, sku, qty: *qty, unit_price_cents }];
                let source = Some(order.clone());
                let id = self.sell(from, role, &customer, lines, rate, Origin::Reorder, source, approval.clone())?;
                return Ok(Reply::done(json!({"order": id, "total_cents": qty * unit_price_cents})));
            }
            Command::ReturnReceive { ret, condition } => return self.receive(from, role, ret, *condition),
            Command::Ship { order } => {
                Body::OrderShipped { order: order.clone(), shipment: order.replacen("O-", "S-", 1) }
            }
            Command::Refund { ret, amount_cents, approval } => Body::RefundIssued {
                refund: format!("F-{:06}", self.state.refunds + 1),
                ret: ret.clone(),
                order: self.state.returns[ret].order.clone(),
                amount_cents: *amount_cents,
                approval: approval.clone(),
            },
            Command::ApprovalRequest { command: inner } => Body::ApprovalRequested {
                approval: format!("A-{:06}", self.state.approvals.len() + 1),
                command_sha256: inner.approval_digest().map_err(Error::Invalid)?,
                tool: inner.parts().map_err(Error::Invalid)?.0,
                order: match inner.as_ref() {
                    Command::ReturnOpen { order, .. }
                    | Command::ExchangeOpen { order, .. }
                    | Command::Reorder { order, .. } => order.clone(),
                    Command::Refund { ret, .. } => self.state.returns[ret].order.clone(),
                    _ => return Err(Fault("not approvable".into()).into()),
                },
                amount_cents: checked.amount_cents,
            },
            Command::ApprovalDecide { approval, grant } => {
                Body::ApprovalDecided { approval: approval.clone(), granted: *grant, expires: self.now + APPROVAL_LIFE }
            }
            Command::OrdersList {}
            | Command::OrdersGet { .. }
            | Command::CatalogSearch { .. }
            | Command::StockGet { .. }
            | Command::PolicyGet { .. } => return Err(Fault("a read that cannot be answered".into()).into()),
        };
        let reply = Reply::of(&body);
        self.record(from, role, None, body)?;
        Ok(reply)
    }

    #[allow(clippy::too_many_arguments)]
    fn return_opened(
        &self,
        order: &str,
        line: i64,
        qty: i64,
        reason: Reason,
        new_sku: Option<&String>,
        approval: &Option<String>,
        checked: &Checked,
    ) -> Body {
        Body::ReturnOpened {
            ret: format!("R-{:06}", self.state.returns.len() + 1),
            order: order.to_owned(),
            line,
            qty,
            reason,
            purpose: if new_sku.is_some() { Purpose::Exchange } else { Purpose::Refund },
            new_sku: new_sku.cloned(),
            due_cents: checked.amount_cents,
            approval: approval.clone(),
        }
    }

    fn receive(&mut self, from: &Origins, role: Role, ret: &str, condition: Condition) -> Result<Reply, Error> {
        let r = self.state.returns[ret].clone();
        let body = Body::ReturnReceived { ret: ret.to_owned(), condition };
        let reply = Reply::of(&body);
        let received = self.record(from, role, None, body)?;
        let Some(new_sku) = r.new_sku else { return Ok(reply) };
        let old = self.known_order(&r.order)?;
        let unit_price_cents = old.line(r.line).ok_or_else(|| unknown("line of", ret))?.unit_price_cents;
        let (customer, vat_rate_pct) = (old.customer.clone(), old.vat_rate_pct);
        let order = format!("O-{:06}", self.state.orders.len() + 1);
        self.record(
            from,
            role,
            Some(received),
            Body::OrderPlaced {
                order: order.clone(),
                customer,
                lines: vec![OrderLine { line: 1, sku: new_sku, qty: r.qty, unit_price_cents }],
                total_cents: r.due_cents,
                vat_rate_pct,
                origin: Origin::Exchange,
                origin_ref: Some(ret.to_owned()),
                approval: None,
            },
        )?;
        self.record(
            from,
            role,
            Some(received),
            Body::CreditTransferred {
                ret: ret.to_owned(),
                from_order: r.order,
                to_order: order,
                amount_cents: r.due_cents,
            },
        )?;
        Ok(reply)
    }

    // ---------------------------------------------------------------- reads

    fn order_view(&self, id: &str, o: &Order, lang: &str) -> Value {
        let status = match (o.delivered, o.shipped) {
            (Some(_), _) => "delivered",
            (None, true) => "shipped",
            (None, false) => "paid",
        };
        let lines: Vec<Value> = o
            .lines
            .iter()
            .map(|l| {
                let names = &self.state.products[&l.sku].names;
                json!({
                    "line": l.line, "sku": l.sku, "name": names.get(lang).or_else(|| names.get("en")),
                    "qty": l.qty, "unit_price_cents": l.unit_price_cents,
                    "returned_qty": o.returned.get(&l.line).copied().unwrap_or(0),
                })
            })
            .collect();
        json!({"order": id, "placed": o.placed, "status": status, "delivered": o.delivered, "lines": lines})
    }

    /// The answer to a read, or `None` if the command is not a read.
    fn read(&self, session: &Session, command: &Command) -> Option<Reply> {
        let s = &self.state;
        let customer = session.ticket.as_ref().and_then(|(id, _)| s.tickets.get(id)).map(|t| &t.customer);
        let lang = customer.and_then(|c| s.customers.get(c)).map_or("en", |c| c.lang.as_str());
        let data = match command {
            Command::OrdersList {} => {
                let ids = customer.and_then(|c| s.customers.get(c)).map_or(&[][..], |c| &c.orders);
                let orders: Vec<Value> = ids.iter().map(|id| self.order_view(id, &s.orders[id], lang)).collect();
                json!({"now": self.now, "orders": orders})
            }
            Command::OrdersGet { order } => {
                json!({"now": self.now, "order": self.order_view(order, s.orders.get(order)?, lang)})
            }
            Command::PolicyGet { order } => {
                let p = self.policy_of(s.orders.get(order)?);
                json!({
                    "policy": p.name, "window_days": p.window_days, "exempt_families": p.exempt_families,
                    "approval_over_cents": p.approval_over_cents,
                })
            }
            Command::StockGet { sku } => json!({"sku": sku, "available": s.stock.get(sku)?.available()}),
            Command::CatalogSearch { query } => {
                let words: Vec<String> = query.split_whitespace().map(str::to_lowercase).collect();
                let hits: Vec<Value> = s
                    .products
                    .iter()
                    .filter(|(sku, p)| {
                        let text = p.names.values().fold(sku.to_lowercase(), |a, n| a + " " + &n.to_lowercase());
                        !words.is_empty() && words.iter().all(|w| text.contains(w))
                    })
                    .take(SEARCH_RESULTS)
                    .map(|(sku, p)| {
                        json!({
                            "sku": sku, "name": p.names.get(lang), "family": p.family, "colour": p.colour,
                            "size": p.size, "price_cents": p.price_cents,
                        })
                    })
                    .collect();
                json!({"products": hits})
            }
            _ => return None,
        };
        Some(Reply::done(data))
    }
}
