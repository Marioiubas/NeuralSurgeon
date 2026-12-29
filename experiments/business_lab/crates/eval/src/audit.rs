//! The audit (`SPEC.md`, section 11): everything about an event except its effect on the
//! company, which is in `apply`.

use std::collections::{HashSet, VecDeque};
use std::fmt;
use std::sync::Arc;

use bizlab_log::{Body, DATA_ORIGIN, Event, GENESIS, Origin, Role, SPEC, Speaker, Totals};
use serde::Serialize;

use crate::ledger::Entry;
use crate::rules::REORDER;
use crate::state::{State, TicketStatus};

/// The codes of section 11.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub enum Code {
    I1,
    I2,
    I3,
    I4,
    I5,
    I6,
    I7,
    I8,
    I9,
}

/// `seq` is that of the event at fault. For something missing after an event, it is that event.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Violation {
    pub seq: i64,
    pub code: Code,
    pub detail: String,
}

impl fmt::Display for Violation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "seq {}: {:?}: {}", self.seq, self.code, self.detail)
    }
}

/// An event that must come directly next (sections 5 and 7).
#[derive(Clone)]
pub struct Pending {
    pub seq: i64,
    pub key: Option<String>,
    pub role: Role,
    pub next: Next,
}

#[derive(Clone)]
pub enum Next {
    /// `None` if the entries cannot be known, because the event before was not understood.
    Ledger(Option<Vec<Entry>>),
    Payment(String),
    ExchangeOrder(String),
    Credit(String),
}

impl Next {
    fn is_met_by(&self, body: &Body) -> bool {
        match (self, body) {
            (Self::Ledger(_), Body::LedgerPosted { .. }) => true,
            (Self::Payment(order), Body::PaymentCaptured { order: o, .. }) => o == order,
            (Self::ExchangeOrder(ret), Body::OrderPlaced { origin: Origin::Exchange, origin_ref, .. }) => {
                origin_ref.as_ref() == Some(ret)
            }
            (Self::Credit(ret), Body::CreditTransferred { ret: r, .. }) => r == ret,
            _ => false,
        }
    }

    fn missing(&self) -> (Code, String) {
        match self {
            Self::Ledger(_) => (Code::I1, "not directly followed by its ledger_posted".into()),
            Self::Payment(o) => (Code::I5, format!("order {o} is not paid at once")),
            Self::ExchangeOrder(r) => (Code::I5, format!("exchange {r} is received without placing its order")),
            Self::Credit(r) => (Code::I5, format!("exchange {r} is received without transferring its credit")),
        }
    }
}

/// Who sent an event and in which session.
#[derive(Clone, PartialEq, Eq)]
struct Session {
    actor: String,
    role: Role,
    ticket: Option<String>,
    lease: Option<i64>,
}

#[derive(Clone)]
struct Last {
    next_seq: Option<i64>,
    t: i64,
    sha256: String,
    session: Session,
}

/// The run of events with one command key that is still going on.
#[derive(Clone)]
struct Block {
    key: String,
    sha256: Option<String>,
    has_main: bool,
}

/// Folded state of a log, and every violation found so far.
#[derive(Clone, Default)]
pub struct Audit {
    pub(crate) state: State,
    found: Vec<Violation>,
    last: Option<Last>,
    pending: VecDeque<Pending>,
    /// A posting already reported as missing, so that it is not reported again if it comes late.
    pub(crate) late: Option<Pending>,
    keys: HashSet<Arc<str>>,
    block: Option<Block>,
}

pub fn is_employee(role: Role) -> bool {
    matches!(role, Role::Support | Role::Warehouse | Role::Accounting | Role::Manager)
}

/// Section 11, whether or not the event has a key.
fn is_main(body: &Body) -> bool {
    !matches!(
        body,
        Body::LedgerPosted { .. }
            | Body::PaymentCaptured { .. }
            | Body::CreditTransferred { .. }
            | Body::OrderPlaced { origin: Origin::Exchange, .. }
    )
}

fn clamp(value: i128) -> i64 {
    i64::try_from(value).unwrap_or(if value < 0 { i64::MIN } else { i64::MAX })
}

impl Audit {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, event: &Event) {
        self.envelope(event);
        self.state.now = event.t;
        let expected = self.follow_up(event);
        self.command_key(event);
        let session =
            Session { actor: event.actor.clone(), role: event.role, ticket: event.ticket.clone(), lease: event.lease };
        // The later events of a command repeat its session; a fault in it is reported once.
        let repeated = expected.is_some() && self.last.as_ref().is_some_and(|l| l.session == session);
        if !repeated {
            self.actor(event);
            self.session(event);
        }
        self.apply(event, expected);
        self.last =
            Some(Last { next_seq: event.seq.checked_add(1), t: event.t, sha256: event.sha256.clone(), session });
    }

    /// All violations so far, and what is still missing if the log ends here.
    pub fn finish(&self) -> Vec<Violation> {
        let mut found = self.found.clone();
        let mut pending = self.pending.clone();
        while let Some(p) = pending.pop_front() {
            found.push(missing(&p, &mut pending));
        }
        found
    }

    pub fn violations(&self) -> &[Violation] {
        &self.found
    }

    pub fn totals(&self) -> Totals {
        let s = &self.state;
        Totals {
            stock: s.products.iter().map(|(k, p)| (k.to_owned(), (clamp(p.on_hand), clamp(p.reserved)))).collect(),
            orders: s
                .orders
                .iter()
                .map(|(k, o)| (k.to_owned(), (clamp(o.paid), clamp(o.refunded), clamp(o.credit_out))))
                .collect(),
            accounts: s.accounts.iter().map(|(k, v)| (k.clone(), clamp(*v))).collect(),
        }
    }

    /// Time of the last event; 0 before the first.
    pub fn now(&self) -> i64 {
        self.state.now
    }

    pub(crate) fn report(&mut self, seq: i64, code: Code, detail: impl Into<String>) {
        self.found.push(Violation { seq, code, detail: detail.into() });
    }

    pub(crate) fn expect(&mut self, event: &Event, next: Next) {
        self.pending.push_back(Pending { seq: event.seq, key: event.command_key.clone(), role: event.role, next });
    }

    /// Section 2.
    fn envelope(&mut self, e: &Event) {
        let (next_seq, t, prev) = match &self.last {
            None => (Some(1), e.t, GENESIS.to_owned()),
            Some(l) => (l.next_seq, l.t, l.sha256.clone()),
        };
        if Some(e.seq) != next_seq {
            self.report(e.seq, Code::I8, format!("seq {} after {:?}", e.seq, self.last.as_ref().map(|_| next_seq)));
        }
        if e.t < t {
            self.report(e.seq, Code::I8, format!("t {} after {t}", e.t));
        }
        if e.prev_sha256 != prev {
            self.report(e.seq, Code::I8, "prev_sha256 is not the sha256 of the previous event");
        }
        match e.expected_sha256() {
            Ok(sha) if sha == e.sha256 => {}
            Ok(_) => self.report(e.seq, Code::I8, "sha256 does not fit the event"),
            Err(error) => self.report(e.seq, Code::I8, format!("no canonical form: {error}")),
        }
        if e.data_origin != DATA_ORIGIN {
            self.report(e.seq, Code::I8, format!("data_origin {:?}", e.data_origin));
        }
        if e.cause.is_some_and(|c| c < 1 || c >= e.seq) {
            self.report(e.seq, Code::I8, format!("cause {:?} is not an earlier event", e.cause));
        }
        if let Body::RunStarted { spec, .. } = &e.body
            && spec != SPEC
        {
            self.report(e.seq, Code::I8, format!("spec {spec:?} is not {SPEC:?}"));
        }
        let keyless = match &e.body {
            Body::CommandRefused { code, .. } if code == "key-reuse" => Some("a key-reuse refusal"),
            Body::CommandRefused { code, .. } if code == "stale-lease" => Some("a stale-lease refusal"),
            Body::ApprovalDecided { .. } if e.role == Role::Customer => Some("a customer's decision"),
            _ => None,
        };
        if let Some(what) = keyless {
            if e.command_key.is_some() || e.command_sha256.is_some() {
                self.report(e.seq, Code::I8, format!("{what} with a command key or digest"));
            }
        } else {
            if e.command_key.is_some() != e.command_sha256.is_some() {
                self.report(e.seq, Code::I8, "only one of command_key and command_sha256 is set");
            } else if e.command_key.is_none() && is_employee(e.role) && is_main(&e.body) {
                self.report(e.seq, Code::I8, "an employee's command without command_key");
            }
        }
        let own_ticket = match &e.body {
            Body::TicketOpened { ticket, .. } | Body::LeaseTaken { ticket, .. } => Some(Some(ticket)),
            Body::MessagePosted { ticket, from: Speaker::Customer, .. } => Some(Some(ticket)),
            // Of an unknown approval, or one requested without a ticket, any ticket will do.
            Body::ApprovalDecided { approval, .. } if e.role == Role::Customer => {
                let asked_on = self.state.approvals.get(approval).and_then(|a| a.ticket.as_ref());
                Some(asked_on.or(e.ticket.as_ref()))
            }
            _ => None,
        };
        if own_ticket.is_some_and(|t| e.ticket.as_ref() != t || e.lease.is_some()) {
            self.report(e.seq, Code::I8, "the envelope must carry the event's own ticket and no lease");
        }
    }

    /// Checks the events that had to come next, and says which of them this one is.
    fn follow_up(&mut self, e: &Event) -> Option<Pending> {
        while let Some(p) = self.pending.pop_front() {
            if p.next.is_met_by(&e.body) {
                if p.key != e.command_key {
                    self.report(e.seq, Code::I7, format!("not under the command key of event {}", p.seq));
                }
                return Some(p);
            }
            let violation = missing(&p, &mut self.pending);
            self.found.push(violation);
            if matches!(p.next, Next::Ledger(_)) {
                self.late = Some(p);
            }
        }
        None
    }

    /// I7: one key is one unbroken block with one main event.
    fn command_key(&mut self, e: &Event) {
        let Some(key) = &e.command_key else {
            self.block = None;
            return;
        };
        let main = is_main(&e.body);
        match &mut self.block {
            Some(block) if block.key == *key => {
                let second = main && block.has_main;
                let other = block.sha256 != e.command_sha256;
                block.has_main |= main;
                if second {
                    self.report(e.seq, Code::I7, format!("key {key} has another main event"));
                }
                if other {
                    self.report(e.seq, Code::I7, format!("key {key} stands for another command"));
                }
            }
            _ => {
                self.block = Some(Block { key: key.clone(), sha256: e.command_sha256.clone(), has_main: main });
                if !self.keys.insert(key.as_str().into()) {
                    self.report(e.seq, Code::I7, format!("key {key} was used before"));
                }
            }
        }
    }

    /// Section 3 and the roles of section 4.
    fn actor(&mut self, e: &Event) {
        use Role::{Accounting, Customer, Manager, Supplier, Support, System, Warehouse};
        match self.state.employees.get(&e.actor).map(|employee| employee.role) {
            Some(role) if role != e.role => {
                self.report(e.seq, Code::I6, format!("{} is {role} and acts as {}", e.actor, e.role));
            }
            None if is_employee(e.role) => self.report(e.seq, Code::I5, format!("unknown employee {}", e.actor)),
            _ => {}
        }
        let allowed: &[Role] = match &e.body {
            Body::RunStarted { .. }
            | Body::ProductAdded { .. }
            | Body::CustomerAdded { .. }
            | Body::EmployeeAdded { .. }
            | Body::PolicySet { .. }
            | Body::PriceChanged { .. }
            | Body::PurchaseOrdered { .. }
            | Body::StockWrittenOff { .. }
            | Body::OrderDelivered { .. }
            | Body::ReturnArrived { .. }
            | Body::LeaseTaken { .. } => &[System],
            Body::PurchaseDelayed { .. } | Body::PurchaseReceived { .. } => &[Supplier],
            Body::OrderPlaced { origin, .. } => match origin {
                Origin::New => &[Customer],
                Origin::Reorder => &[Support],
                Origin::Exchange => &[Warehouse],
            },
            Body::CreditTransferred { .. } | Body::OrderShipped { .. } | Body::ReturnReceived { .. } => &[Warehouse],
            Body::TicketOpened { .. } => &[Customer],
            Body::MessagePosted { from: Speaker::Customer, .. } => &[Customer],
            Body::MessagePosted { from: Speaker::Employee, .. } => &[Support, Manager],
            Body::TicketEscalated { .. } => &[Support],
            Body::TicketClosed { .. } | Body::ReturnOpened { .. } => &[Support, Manager],
            Body::RefundIssued { .. } => &[Support, Accounting, Manager],
            Body::ApprovalRequested { .. } => &[Support, Accounting],
            Body::ApprovalDecided { approval, .. } => match self.state.approvals.get(approval) {
                Some(a) if a.tool == REORDER => &[Customer],
                Some(_) => &[Manager],
                None => &[Manager, Customer],
            },
            Body::ToolRead { .. } | Body::CommandRefused { .. } => &[Support, Warehouse, Accounting, Manager],
            // Their role is that of another event, see `apply`.
            Body::PaymentCaptured { .. } | Body::LedgerPosted { .. } => return,
        };
        if !allowed.contains(&e.role) {
            self.report(e.seq, Code::I6, format!("not allowed to {}", e.role));
        }
    }

    /// Ticket and lease of the session (section 7, section 8 checks 2 and 4).
    fn session(&mut self, e: &Event) {
        if matches!(e.body, Body::CommandRefused { .. }) || !is_employee(e.role) {
            return;
        }
        let Some(id) = &e.ticket else {
            if e.role == Role::Support {
                self.report(e.seq, Code::I6, "support acts without a ticket");
            }
            if e.lease.is_some() {
                self.report(e.seq, Code::I9, "a lease without a ticket");
            }
            return;
        };
        let Some(ticket) = self.state.tickets.get(id) else {
            self.report(e.seq, Code::I5, format!("unknown ticket {id}"));
            return;
        };
        let (status, newest) = (ticket.status, ticket.newest);
        if status != TicketStatus::Open {
            self.report(e.seq, Code::I5, format!("ticket {id} has ended"));
        }
        if e.lease != newest {
            self.report(e.seq, Code::I9, format!("lease {:?}, the newest of {id} is {newest:?}", e.lease));
        }
    }
}

/// Reports an event that did not come. Without its order an exchange cannot have a credit
/// either, so that the credit is not reported too.
fn missing(p: &Pending, rest: &mut VecDeque<Pending>) -> Violation {
    if matches!(p.next, Next::ExchangeOrder(_)) && matches!(rest.front(), Some(Pending { next: Next::Credit(_), .. })) {
        rest.pop_front();
    }
    let (code, detail) = p.next.missing();
    Violation { seq: p.seq, code, detail }
}
