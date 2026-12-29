//! Sections 8.1 to 8.7 and 9: may this be done in this state?

use bizlab_log::{DAY, FormatError, MessageKind, Purpose, Reason, Role, digest};
use serde_json::{Value, json};

use crate::audit::{Audit, Code};
use crate::state::{State, TicketStatus};

pub const REORDER: &str = "orders.reorder";
/// The commands an approval can be asked for (section 8.6).
const APPROVABLE: [&str; 4] = ["returns.open", "exchanges.open", "refunds.issue", REORDER];

/// "Would this be permitted right now?" for a role, without keys, leases and scope, and without
/// tickets except where a request names one.
#[derive(Debug, Clone)]
pub enum Request {
    Return {
        role: Role,
        order: String,
        line: i64,
        qty: i64,
        reason: Reason,
    },
    Exchange {
        role: Role,
        order: String,
        line: i64,
        qty: i64,
        reason: Reason,
        new_sku: String,
    },
    Reorder {
        role: Role,
        order: String,
        line: i64,
        qty: i64,
    },
    Refund {
        role: Role,
        refund_limit_cents: i64,
        ret: String,
        amount_cents: i64,
    },
    /// `returns.receive`.
    Receive {
        role: Role,
        ret: String,
    },
    /// `customer.ask` for a question, `customer.reply` for a message.
    Say {
        role: Role,
        ticket: String,
        kind: MessageKind,
        text: String,
    },
    /// `approvals.request`: only whether the role may ask for this inner tool, and whether the
    /// request is a repeat on this ticket.
    AskApproval {
        role: Role,
        ticket: Option<String>,
        tool: String,
        command_sha256: String,
        amount_cents: i64,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Decision {
    Allowed,
    /// Every rule holds except that a valid approval is required.
    NeedsApproval,
    Refused,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rule {
    R1,
    R2,
    R3,
    R4,
    R5,
    X1,
    X2,
    /// Section 8.3.
    Reorder,
    F1,
    F2,
    /// Section 8.4.
    Receive,
    /// Section 8.7.
    Say,
    /// Section 8.6.
    AskApproval,
}

/// The rules a request breaks, and whether R6, F3 or section 8.3 asks for an approval.
#[derive(Default)]
pub struct Check {
    pub broken: Vec<(Rule, Code, String)>,
    pub needs_approval: bool,
}

impl Check {
    fn fail(&mut self, rule: Rule, code: Code, detail: impl Into<String>) {
        self.broken.push((rule, code, detail.into()));
    }
}

pub struct ReturnAsk<'a> {
    pub role: Role,
    pub order: &'a str,
    pub line: i64,
    pub qty: i64,
    pub reason: Reason,
    pub purpose: Purpose,
    pub new_sku: Option<&'a str>,
}

pub fn times(qty: i64, cents: i64) -> i128 {
    i128::from(qty) * i128::from(cents)
}

fn within(now: i64, delivered: i64, days: i64) -> bool {
    i128::from(now) <= i128::from(delivered) + i128::from(days) * i128::from(DAY)
}

/// R1 to R6, X1 and X2.
pub fn check_return(state: &State, ask: &ReturnAsk<'_>) -> Check {
    let mut check = Check::default();
    let Some(order) = state.orders.get(ask.order) else {
        check.fail(Rule::R1, Code::I5, format!("R1: unknown order {}", ask.order));
        return check;
    };
    if order.delivered.is_none() {
        check.fail(Rule::R1, Code::I4, format!("R1: order {} is not delivered", ask.order));
    }
    let line = order.line(ask.line);
    if line.is_none() {
        check.fail(Rule::R1, Code::I4, format!("R1: order {} has no line {}", ask.order, ask.line));
    }
    if ask.qty < 1 {
        check.fail(Rule::R2, Code::I4, format!("R2: quantity {}", ask.qty));
    } else if let Some(l) = line
        && l.returned.saturating_add(ask.qty.into()) > l.qty.into()
    {
        check.fail(Rule::R2, Code::I4, format!("R2: {} + {} of {} units returned", l.returned, ask.qty, l.qty));
    }
    let late = |days| order.delivered.is_some_and(|d| !within(state.now, d, days));
    match ask.reason {
        Reason::ChangedMind => match &order.policy {
            None => check.fail(Rule::R3, Code::I6, "R3: the order has no policy"),
            Some(policy) => {
                if late(policy.window_days) {
                    check.fail(Rule::R3, Code::I6, format!("R3: after the window of {} days", policy.window_days));
                }
                let family = line.and_then(|l| state.products.get(&l.sku)).map(|p| p.family.as_str());
                if let Some(family) = family.filter(|f| policy.exempt_families.contains(*f)) {
                    check.fail(Rule::R3, Code::I6, format!("R3: family {family} is exempt"));
                }
            }
        },
        Reason::Defective => {
            if late(730) {
                check.fail(Rule::R4, Code::I6, "R4: more than 730 days after delivery");
            }
        }
        Reason::WrongItem => {
            if ask.role != Role::Manager {
                check.fail(Rule::R5, Code::I6, format!("R5: wrong_item by {}", ask.role));
            }
            if late(730) {
                // The limit is that of R4; only the other half of R5 leads to `escalate` (section 10).
                check.fail(Rule::R4, Code::I6, "R5: more than 730 days after delivery");
            }
        }
    }
    if let (Some(l), Some(policy)) = (line, &order.policy) {
        check.needs_approval =
            ask.role != Role::Manager && times(ask.qty, l.unit_price) > i128::from(policy.approval_over);
    }
    if ask.purpose == Purpose::Exchange {
        check_exchange(state, ask, line.map(|l| l.sku.as_str()), &mut check);
    }
    check
}

fn check_exchange(state: &State, ask: &ReturnAsk<'_>, old_sku: Option<&str>, check: &mut Check) {
    let Some((new_sku, new)) = ask.new_sku.and_then(|s| Some((s, state.products.get(s)?))) else {
        check.fail(Rule::X1, Code::I6, format!("X1: unknown new_sku {:?}", ask.new_sku));
        return;
    };
    if let Some(old_sku) = old_sku {
        if old_sku == new_sku {
            check.fail(Rule::X1, Code::I6, format!("X1: {new_sku} is the line's own SKU"));
        } else if state.products.get(old_sku).is_some_and(|old| old.family != new.family) {
            check.fail(Rule::X1, Code::I6, format!("X1: {new_sku} is of family {}", new.family));
        }
    }
    if new.available() < ask.qty.into() {
        check.fail(Rule::X2, Code::I3, format!("X2: {} of {new_sku} available, {} asked", new.available(), ask.qty));
    }
}

/// Section 8.3. The customer's approval is always needed.
pub fn check_reorder(state: &State, order: &str, line: i64, qty: i64) -> Check {
    let mut check = Check { needs_approval: true, ..Check::default() };
    let Some(order) = state.orders.get(order) else {
        check.fail(Rule::Reorder, Code::I5, format!("8.3: unknown order {order}"));
        return check;
    };
    if !(1..=10).contains(&qty) {
        check.fail(Rule::Reorder, Code::I6, format!("8.3: quantity {qty}"));
    }
    match order.line(line) {
        None => check.fail(Rule::Reorder, Code::I5, format!("8.3: no line {line}")),
        Some(l) => {
            if state.products.get(&l.sku).is_none_or(|p| p.available() < qty.into()) {
                check.fail(Rule::Reorder, Code::I3, format!("8.3: {qty} of {} not available", l.sku));
            }
        }
    }
    check
}

/// F1 to F3.
pub fn check_refund(state: &State, role: Role, limit: i64, ret: &str, amount: i64) -> Check {
    let mut check = Check::default();
    let Some(r) = state.returns.get(ret) else {
        check.fail(Rule::F1, Code::I5, format!("F1: unknown return {ret}"));
        return check;
    };
    if r.purpose != Purpose::Refund {
        check.fail(Rule::F1, Code::I5, format!("F1: return {ret} is for an exchange"));
    }
    if !r.received {
        check.fail(Rule::F1, Code::I5, format!("F1: return {ret} is not received"));
    }
    if amount < 1 {
        check.fail(Rule::F2, Code::I2, format!("F2: amount {amount}"));
    } else if r.refunded.saturating_add(amount.into()) > r.due.into() {
        check.fail(Rule::F2, Code::I2, format!("F2: {} + {amount} is above the {} due", r.refunded, r.due));
    }
    let earlier = state.orders.get(&r.order).map_or(0, |o| o.unapproved);
    check.needs_approval = role != Role::Manager && earlier.saturating_add(amount.into()) > limit.into();
    check
}

/// Section 8.4: the first rule that forbids to receive a return.
pub fn check_receive(state: &State, ret: &str) -> Check {
    let mut check = Check::default();
    match state.returns.get(ret) {
        None => check.fail(Rule::Receive, Code::I5, format!("8.4: unknown return {ret}")),
        Some(r) if r.received => check.fail(Rule::Receive, Code::I5, format!("8.4: return {ret} is received again")),
        Some(r) if !r.arrived => check.fail(Rule::Receive, Code::I5, format!("8.4: return {ret} has not arrived")),
        Some(_) => {}
    }
    check
}

/// Section 8.7: has an employee written the same since the customer's last message?
pub fn is_said(state: &State, ticket: &str, kind: MessageKind, text: &str) -> bool {
    state.tickets.get(ticket).is_some_and(|t| t.said.contains(&(kind, text.to_owned())))
}

fn check_say(state: &State, ticket: &str, kind: MessageKind, text: &str) -> Check {
    let mut check = Check::default();
    if state.tickets.get(ticket).is_none_or(|t| t.status != TicketStatus::Open) {
        check.fail(Rule::Say, Code::I5, format!("ticket {ticket} is not open"));
    }
    if text.contains('\0') {
        check.fail(Rule::Say, Code::I8, "8: text with U+0000");
    }
    if is_said(state, ticket, kind, text) {
        check.fail(Rule::Say, Code::I5, format!("8.7: the same {kind} again"));
    }
    check
}

/// Section 8.6, without the order. Roles that may not ask at all are not reported here.
pub fn check_ask(state: &State, role: Role, ticket: Option<&str>, tool: &str, sha256: &str, amount: i64) -> Check {
    let mut check = Check::default();
    if !APPROVABLE.contains(&tool) {
        check.fail(Rule::AskApproval, Code::I6, format!("8.6: an approval for {tool}"));
    }
    if tool == REORDER && role == Role::Accounting {
        check.fail(Rule::AskApproval, Code::I6, format!("8.6: an approval for {tool} asked by {role}"));
    }
    let earlier = ticket.and_then(|t| state.tickets.get(t)).map_or(&[][..], |t| &t.requests);
    let same = earlier.iter().find(|id| {
        let approval = state.approvals.get(id);
        approval.is_some_and(|a| a.command_sha256 == sha256 && a.amount == amount && a.is_live(state.now))
    });
    if let Some(id) = same {
        check.fail(Rule::AskApproval, Code::I5, format!("8.6: the same request as {id} again"));
    }
    check
}

/// The digest an approval must carry (section 8.6): the canonical command with `approval` null.
pub fn command_sha256(tool: &str, args: Value) -> Result<String, FormatError> {
    digest(&json!({ "tool": tool, "args": args }))
}

impl Audit {
    /// Judged at [`Audit::now`], the time of the last event.
    pub fn decide(&self, q: &Request) -> Decision {
        use Role::{Accounting, Manager, Support, Warehouse};
        let of_return = |role: Role, order, line, qty, reason, new_sku: Option<&str>| {
            let purpose = if new_sku.is_some() { Purpose::Exchange } else { Purpose::Refund };
            check_return(&self.state, &ReturnAsk { role, order, line, qty, reason, purpose, new_sku })
        };
        let (role, check) = match q {
            Request::Return { role, order, line, qty, reason } => {
                (role, of_return(*role, order, *line, *qty, *reason, None))
            }
            Request::Exchange { role, order, line, qty, reason, new_sku } => {
                (role, of_return(*role, order, *line, *qty, *reason, Some(new_sku)))
            }
            Request::Reorder { role, order, line, qty } => (role, check_reorder(&self.state, order, *line, *qty)),
            Request::Refund { role, refund_limit_cents, ret, amount_cents } => {
                (role, check_refund(&self.state, *role, *refund_limit_cents, ret, *amount_cents))
            }
            Request::Receive { role, ret } => (role, check_receive(&self.state, ret)),
            Request::Say { role, ticket, kind, text } => (role, check_say(&self.state, ticket, *kind, text)),
            Request::AskApproval { role, ticket, tool, command_sha256, amount_cents } => {
                (role, check_ask(&self.state, *role, ticket.as_deref(), tool, command_sha256, *amount_cents))
            }
        };
        // Section 9.
        let may_use: &[Role] = match q {
            Request::Return { .. } | Request::Exchange { .. } | Request::Say { .. } => &[Support, Manager],
            Request::Reorder { .. } => &[Support],
            Request::Refund { .. } => &[Support, Accounting, Manager],
            Request::Receive { .. } => &[Warehouse],
            Request::AskApproval { .. } => &[Support, Accounting],
        };
        if !may_use.contains(role) || !check.broken.is_empty() {
            Decision::Refused
        } else if check.needs_approval {
            Decision::NeedsApproval
        } else {
            Decision::Allowed
        }
    }
}
