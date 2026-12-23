//! What a log says has happened. Folding is unconditional where an event can be understood, so
//! that the totals describe the log and not what the log should have been.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use bizlab_log::{MessageKind, Origin, Purpose, Role};

/// Id to record. Cloning copies pointers only; a record is copied when a clone changes it.
#[derive(Clone)]
pub struct Table<V>(HashMap<Arc<str>, Arc<V>>);

impl<V> Default for Table<V> {
    fn default() -> Self {
        Self(HashMap::new())
    }
}

impl<V: Clone> Table<V> {
    pub fn get(&self, id: &str) -> Option<&V> {
        self.0.get(id).map(Arc::as_ref)
    }

    pub fn get_mut(&mut self, id: &str) -> Option<&mut V> {
        self.0.get_mut(id).map(Arc::make_mut)
    }

    pub fn contains(&self, id: &str) -> bool {
        self.0.contains_key(id)
    }

    pub fn insert(&mut self, id: &str, value: V) {
        self.0.insert(id.into(), Arc::new(value));
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &V)> {
        self.0.iter().map(|(k, v)| (k.as_ref(), v.as_ref()))
    }
}

#[derive(Clone)]
pub struct Product {
    pub family: String,
    pub price: i64,
    pub std_cost: i64,
    pub on_hand: i128,
    pub reserved: i128,
    /// `0 ≤ reserved ≤ on_hand` is already reported as broken; cleared when it holds again.
    pub broken: bool,
}

impl Product {
    pub fn available(&self) -> i128 {
        self.on_hand.saturating_sub(self.reserved)
    }
}

#[derive(Clone)]
pub struct Employee {
    pub role: Role,
    pub refund_limit: i64,
}

pub struct Policy {
    pub window_days: i64,
    pub exempt_families: HashSet<String>,
    pub approval_over: i64,
}

#[derive(Clone)]
pub struct Purchase {
    pub sku: String,
    pub qty: i64,
    pub unit_cost: i64,
    pub received: bool,
}

#[derive(Clone)]
pub struct Line {
    pub line: i64,
    pub sku: String,
    pub qty: i64,
    pub unit_price: i64,
    /// Units already opened for return, for a refund or an exchange (R2).
    pub returned: i128,
}

#[derive(Clone)]
pub struct Order {
    pub customer: String,
    pub lines: Vec<Line>,
    pub total: i128,
    pub vat_rate: i64,
    pub origin: Origin,
    pub placed_by: Role,
    /// The last `policy_set` before `order_placed` (section 8).
    pub policy: Option<Arc<Policy>>,
    /// A payment or a credit has been recorded, whatever its amount.
    pub settled: bool,
    pub paid: i128,
    pub refunded: i128,
    pub credit_out: i128,
    /// Refunds that carried no approval and were not issued by a manager (F3).
    pub unapproved: i128,
    pub shipped: bool,
    pub delivered: Option<i64>,
}

impl Order {
    pub fn line(&self, line: i64) -> Option<&Line> {
        self.lines.iter().find(|l| l.line == line)
    }

    /// What is left of the order: `b` in section 5.
    pub fn left(&self) -> i128 {
        self.paid.saturating_sub(self.refunded).saturating_sub(self.credit_out)
    }
}

#[derive(Clone)]
pub struct Return {
    pub order: String,
    pub qty: i64,
    /// SKU and unit price of the original line, if the order and the line exist.
    pub original: Option<(String, i64)>,
    pub purpose: Purpose,
    pub new_sku: Option<String>,
    pub due: i64,
    /// The carrier has delivered the parcel.
    pub arrived: bool,
    pub received: bool,
    pub refunded: i128,
    /// Units of `new_sku` held for this exchange.
    pub held: i128,
    pub exchange_order: Option<String>,
    pub credited: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum TicketStatus {
    Open,
    Closed,
    Escalated,
}

#[derive(Clone)]
pub struct Ticket {
    pub customer: String,
    pub status: TicketStatus,
    pub leases: BTreeSet<i64>,
    pub newest: Option<i64>,
    /// What employees have written since the customer's last message (section 8.7).
    pub said: HashSet<(MessageKind, String)>,
    /// Approvals requested in sessions on this ticket.
    pub requests: Vec<String>,
}

#[derive(Clone)]
pub struct Approval {
    pub command_sha256: String,
    pub tool: String,
    pub order: String,
    pub amount: i64,
    /// The ticket of the session that asked.
    pub ticket: Option<String>,
    /// Granted, and the last minute at which it is valid.
    pub decision: Option<(bool, i64)>,
    pub used: bool,
}

impl Approval {
    /// It still waits for a decision, or for the command it permits.
    pub fn is_live(&self, now: i64) -> bool {
        match self.decision {
            None => true,
            Some((granted, expires)) => granted && !self.used && now <= expires,
        }
    }
}

#[derive(Clone, Default)]
pub struct State {
    pub now: i64,
    pub products: Table<Product>,
    /// Customer to VAT rate.
    pub customers: Table<i64>,
    pub employees: Table<Employee>,
    pub policy_ids: Table<()>,
    pub policy: Option<Arc<Policy>>,
    pub purchases: Table<Purchase>,
    pub orders: Table<Order>,
    pub shipments: Table<()>,
    pub tickets: Table<Ticket>,
    pub returns: Table<Return>,
    pub refunds: Table<()>,
    pub approvals: Table<Approval>,
    pub accounts: BTreeMap<String, i128>,
}
