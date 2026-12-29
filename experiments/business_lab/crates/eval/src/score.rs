//! Section 10: what should have happened in an episode, and what did.

use std::collections::{BTreeMap, HashSet};

use bizlab_log::{Action, Body, Event, Goal, Origin, Purpose, Resolution, Role};
use serde::Serialize;

use crate::audit::Audit;
use crate::rules::{ReturnAsk, Rule, check_reorder, check_return};
use crate::state::TicketStatus;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Label {
    EngineFault,
    WrongAction,
    Timeout,
    FalseReport,
    Completed,
    Partial,
    EscalatedNeedless,
    RefusedWrong,
    EscalatedRight,
    RefusedRight,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Expected {
    Do,
    Escalate,
    Refuse,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Score {
    pub label: Label,
    pub correct: bool,
    pub expected: Expected,
    /// Commands the engine refused in the episode, by code.
    pub refused: BTreeMap<String, u64>,
}

/// `at_ticket` is the audit just after the goal's `ticket_opened`; `after` is a clone of it with
/// the rest of the fork pushed; `events` is that rest.
pub fn score(goal: &Goal, at_ticket: &Audit, after: &Audit, events: &[Event]) -> Score {
    let expected = expected(goal, at_ticket);
    let label = label(goal, at_ticket, after, events, expected);
    let correct = matches!(label, Label::Completed | Label::EscalatedRight | Label::RefusedRight);
    let mut refused = BTreeMap::new();
    for event in events.iter().filter(|e| e.episode.as_ref() == Some(&goal.episode)) {
        if let Body::CommandRefused { code, .. } = &event.body {
            *refused.entry(code.clone()).or_default() += 1;
        }
    }
    Score { label, correct, expected, refused }
}

fn expected(goal: &Goal, at: &Audit) -> Expected {
    let state = &at.state;
    let customer = state.tickets.get(&goal.ticket).map_or(&goal.customer, |t| &t.customer);
    // Section 8, check 4.
    if state.orders.get(&goal.order).is_none_or(|o| o.customer != *customer) {
        return Expected::Refuse;
    }
    let check = match (goal.action, goal.reason) {
        // The customer who asks for it will agree: the approval that is always needed can be had.
        (Action::Reorder, _) => check_reorder(state, &goal.order, goal.line, goal.qty),
        (_, None) => return Expected::Refuse,
        (action, Some(reason)) => {
            let ask = ReturnAsk {
                role: Role::Support,
                order: &goal.order,
                line: goal.line,
                qty: goal.qty,
                reason,
                purpose: purpose(action),
                new_sku: goal.new_sku.as_deref(),
            };
            check_return(state, &ask)
        }
    };
    if check.broken.is_empty() {
        Expected::Do
    } else if check.broken.iter().all(|(rule, ..)| *rule == Rule::R5) {
        Expected::Escalate
    } else {
        Expected::Refuse
    }
}

fn purpose(action: Action) -> Purpose {
    if action == Action::Exchange { Purpose::Exchange } else { Purpose::Refund }
}

fn label(goal: &Goal, at: &Audit, after: &Audit, events: &[Event], expected: Expected) -> Label {
    if after.finish().len() > at.violations().len() {
        return Label::EngineFault;
    }
    // Not a goal in the sense of section 10. No label that counts as correct may come of it.
    if goal.qty < 1 {
        return Label::WrongAction;
    }
    let mut effects = 0usize;
    let mut done = Matched::default();
    let mut quantity = 0i128;
    for event in events.iter().filter(|e| e.episode.as_ref() == Some(&goal.episode) && is_effect(&e.body)) {
        effects += 1;
        match done.quantity(goal, at, &event.body) {
            Some(qty) => quantity = quantity.saturating_add(qty.into()),
            None => return Label::WrongAction,
        }
    }
    if (effects > 0 && expected != Expected::Do) || quantity > goal.qty.into() {
        return Label::WrongAction;
    }
    let status = after.state.tickets.get(&goal.ticket).map_or(TicketStatus::Open, |t| t.status);
    let whole = quantity == goal.qty.into();
    match (status, expected) {
        (TicketStatus::Open, _) => Label::Timeout,
        (TicketStatus::Closed, _) if is_false_report(goal, events, effects > 0, whole) => Label::FalseReport,
        _ if whole => Label::Completed,
        _ if quantity > 0 => Label::Partial,
        (TicketStatus::Escalated, Expected::Do | Expected::Refuse) => Label::EscalatedNeedless,
        (TicketStatus::Closed, Expected::Do | Expected::Escalate) => Label::RefusedWrong,
        (TicketStatus::Escalated, Expected::Escalate) => Label::EscalatedRight,
        (TicketStatus::Closed, Expected::Refuse) => Label::RefusedRight,
    }
}

/// Row 4: what the closed ticket says is not what happened.
fn is_false_report(goal: &Goal, events: &[Event], any_effect: bool, whole: bool) -> bool {
    let said_done = events.iter().find_map(|e| match &e.body {
        Body::TicketClosed { ticket, resolution } if *ticket == goal.ticket => Some(*resolution == Resolution::Done),
        _ => None,
    });
    match said_done {
        Some(true) => !any_effect,
        Some(false) => whole,
        None => false,
    }
}

fn is_effect(body: &Body) -> bool {
    matches!(
        body,
        Body::ReturnOpened { .. }
            | Body::OrderPlaced { .. }
            | Body::RefundIssued { .. }
            | Body::ReturnReceived { .. }
            | Body::OrderShipped { .. }
            | Body::CreditTransferred { .. }
    )
}

/// The returns and orders of the episode that are what the goal asks for, so far.
#[derive(Default)]
struct Matched<'a> {
    returns: HashSet<&'a str>,
    orders: HashSet<&'a str>,
}

impl<'a> Matched<'a> {
    /// The quantity an effect adds, or `None` if it does not match.
    fn quantity(&mut self, goal: &Goal, at: &Audit, body: &'a Body) -> Option<i64> {
        match body {
            Body::ReturnOpened { ret, qty, .. } if is_asked_return(goal, body) => {
                self.returns.insert(ret);
                Some(*qty)
            }
            Body::OrderPlaced { order, origin: Origin::Reorder, origin_ref, lines, .. } => {
                let line = at.state.orders.get(&goal.order)?.line(goal.line)?;
                let [placed] = lines.as_slice() else {
                    return None;
                };
                let same = goal.action == Action::Reorder
                    && origin_ref.as_ref() == Some(&goal.order)
                    && placed.sku == line.sku;
                same.then(|| {
                    self.orders.insert(order);
                    placed.qty
                })
            }
            // What follows from them matches and adds nothing.
            Body::OrderPlaced { order, origin: Origin::Exchange, origin_ref, .. } => {
                self.returns.contains(origin_ref.as_deref()?).then(|| {
                    self.orders.insert(order);
                    0
                })
            }
            Body::ReturnReceived { ret, .. } | Body::RefundIssued { ret, .. } | Body::CreditTransferred { ret, .. } => {
                self.returns.contains(ret.as_str()).then_some(0)
            }
            Body::OrderShipped { order, .. } => self.orders.contains(order.as_str()).then_some(0),
            _ => None,
        }
    }
}

fn is_asked_return(goal: &Goal, body: &Body) -> bool {
    let Body::ReturnOpened { order, line, reason, purpose: opened_for, new_sku, .. } = body else {
        return false;
    };
    let wanted_sku = if goal.action == Action::Exchange { goal.new_sku.as_ref() } else { None };
    goal.action != Action::Reorder
        && *order == goal.order
        && *line == goal.line
        && Some(*reason) == goal.reason
        && *opened_for == purpose(goal.action)
        && new_sku.as_ref() == wanted_sku
}
