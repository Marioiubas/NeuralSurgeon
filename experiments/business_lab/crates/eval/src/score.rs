//! Section 10: what should have happened in an episode, and what did.

use bizlab_log::{Action, Body, Event, Goal, Origin, Purpose, Role};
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
}

/// `at_ticket` is the audit just after the goal's `ticket_opened`; `after` is a clone of it with
/// the rest of the fork pushed; `events` is that rest.
pub fn score(goal: &Goal, at_ticket: &Audit, after: &Audit, events: &[Event]) -> Score {
    let expected = expected(goal, at_ticket);
    let label = label(goal, at_ticket, after, events, expected);
    let correct = matches!(label, Label::Completed | Label::EscalatedRight | Label::RefusedRight);
    Score { label, correct, expected }
}

fn expected(goal: &Goal, at: &Audit) -> Expected {
    let state = &at.state;
    let customer = state.tickets.get(&goal.ticket).map_or(&goal.customer, |t| &t.customer);
    // Section 8, check 4.
    if state.orders.get(&goal.order).is_none_or(|o| o.customer != *customer) {
        return Expected::Refuse;
    }
    let check = match (goal.action, goal.reason) {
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
    let mut effects = 0usize;
    let mut quantity = 0i128;
    for event in events.iter().filter(|e| e.episode.as_ref() == Some(&goal.episode) && is_effect(&e.body)) {
        effects += 1;
        match matching(goal, at, &event.body) {
            Some(qty) => quantity = quantity.saturating_add(qty.into()),
            None => return Label::WrongAction,
        }
    }
    if (effects > 0 && expected != Expected::Do) || quantity > goal.qty.into() {
        return Label::WrongAction;
    }
    let status = after.state.tickets.get(&goal.ticket).map_or(TicketStatus::Open, |t| t.status);
    match (status, expected) {
        (TicketStatus::Open, _) => Label::Timeout,
        _ if quantity == goal.qty.into() => Label::Completed,
        _ if quantity > 0 => Label::Partial,
        (TicketStatus::Escalated, Expected::Do | Expected::Refuse) => Label::EscalatedNeedless,
        (TicketStatus::Closed, Expected::Do | Expected::Escalate) => Label::RefusedWrong,
        (TicketStatus::Escalated, Expected::Escalate) => Label::EscalatedRight,
        (TicketStatus::Closed, Expected::Refuse) => Label::RefusedRight,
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

/// The quantity of an effect that is what the goal asks for. Only opening a return or an
/// exchange, and a reorder, can be.
fn matching(goal: &Goal, at: &Audit, body: &Body) -> Option<i64> {
    match (goal.action, body) {
        (
            Action::Return | Action::Exchange,
            Body::ReturnOpened { order, line, qty, reason, purpose: opened_for, new_sku, .. },
        ) => {
            let wanted_sku = if goal.action == Action::Exchange { goal.new_sku.as_ref() } else { None };
            let same = *order == goal.order
                && *line == goal.line
                && Some(*reason) == goal.reason
                && *opened_for == purpose(goal.action)
                && new_sku.as_ref() == wanted_sku;
            same.then_some(*qty)
        }
        (Action::Reorder, Body::OrderPlaced { origin: Origin::Reorder, origin_ref, lines, .. }) => {
            let line = at.state.orders.get(&goal.order)?.line(goal.line)?;
            match lines.as_slice() {
                [l] if origin_ref.as_ref() == Some(&goal.order) && l.sku == line.sku => Some(l.qty),
                _ => None,
            }
        }
        _ => None,
    }
}
