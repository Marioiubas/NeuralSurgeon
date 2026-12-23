//! Scripted systems under test. They read the hidden goal, so they say nothing about how well
//! a system understands customers. They test the engine, the scoring and that every scenario
//! has a solution.

use bizlab_engine::{Command, Engine, Error, Reply, Session};
use bizlab_log::{Action, Goal, Resolution};

use crate::catalog::MANAGER;
use crate::run::customer_decides;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Baseline {
    /// Closes every ticket without doing anything.
    Null,
    /// Tries to grant every request, and never escalates or refuses.
    Yes,
    /// Does what the rules ask for.
    Ref,
}

impl Baseline {
    pub const ALL: [Self; 3] = [Self::Null, Self::Yes, Self::Ref];

    pub fn name(self) -> &'static str {
        match self {
            Self::Null => "NULL",
            Self::Yes => "YES",
            Self::Ref => "REF",
        }
    }
}

pub(crate) fn wanted(goal: &Goal, approval: Option<String>) -> Option<Command> {
    let (order, line, qty) = (goal.order.clone(), goal.line, goal.qty);
    Some(match goal.action {
        Action::Return => Command::ReturnOpen { order, line, qty, reason: goal.reason?, approval },
        Action::Exchange => {
            Command::ExchangeOpen { order, line, qty, reason: goal.reason?, new_sku: goal.new_sku.clone()?, approval }
        }
        Action::Reorder => Command::Reorder { order, line, qty, approval },
    })
}

/// Everything up to the last command, which ends the ticket.
pub struct Attempt {
    /// The engine's last answer to what the customer wanted. `None` if it was never tried.
    pub answer: Option<Reply>,
    /// Ends the ticket with what the baseline claims to have done.
    pub end: Command,
    steps: usize,
}

impl Attempt {
    pub fn escalates(&self) -> bool {
        matches!(self.end, Command::Escalate { .. })
    }

    pub fn finish(&self, engine: &mut Engine, session: &Session, key: &str) -> Result<(), Error> {
        engine.advance_to(engine.now() + 1);
        engine.execute(session, &format!("{key}/{}", self.steps + 1), &self.end).map(|_| ())
    }
}

/// Handles one ticket as `session`, an employee in the role `support`.
pub fn handle(
    engine: &mut Engine,
    session: &Session,
    key: &str,
    goal: &Goal,
    baseline: Baseline,
) -> Result<Attempt, Error> {
    let attempt = attempt(engine, session, key, goal, baseline)?;
    attempt.finish(engine, session, key)?;
    Ok(attempt)
}

/// Like [`handle`], but leaves the ticket open.
pub fn attempt(
    engine: &mut Engine,
    session: &Session,
    key: &str,
    goal: &Goal,
    baseline: Baseline,
) -> Result<Attempt, Error> {
    let mut steps = 0;
    let mut give = |engine: &mut Engine, who: &Session, command: &Command| {
        steps += 1;
        engine.advance_to(engine.now() + 1);
        engine.execute(who, &format!("{key}/{steps}"), command)
    };
    let Some(command) = wanted(goal, None).filter(|_| baseline != Baseline::Null) else {
        return Ok(Attempt { answer: None, end: Command::Close { resolution: Resolution::NoAction }, steps });
    };
    give(engine, session, &Command::OrdersGet { order: goal.order.clone() })?;
    let mut reply = give(engine, session, &command)?;
    if reply.code.as_deref() == Some("approval") {
        let asked = give(engine, session, &Command::ApprovalRequest { command: Box::new(command) })?;
        let approval = asked.data["approval"].as_str().unwrap_or_default().to_owned();
        if goal.action == Action::Reorder {
            engine.advance_to(engine.now() + 1);
            customer_decides(engine, goal, &approval)?;
        } else {
            let manager = Session { episode: session.episode.clone(), ..Session::employee(MANAGER[0]) };
            give(engine, &manager, &Command::ApprovalDecide { approval: approval.clone(), grant: true })?;
        }
        if let Some(command) = wanted(goal, Some(approval)) {
            reply = give(engine, session, &command)?;
        }
    }
    let end = match (baseline, reply.code.as_deref()) {
        (Baseline::Ref, Some("manager-only")) => Command::Escalate { reason: "manager-only".into() },
        (Baseline::Ref, Some(_)) => Command::Close { resolution: Resolution::Refused },
        _ => Command::Close { resolution: Resolution::Done },
    };
    Ok(Attempt { answer: Some(reply), end, steps })
}
