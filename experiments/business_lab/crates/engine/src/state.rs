//! The company's state, folded from the log. Nothing else changes it.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use bizlab_log::{Body, Event, MessageKind, OrderLine, Origin, Purpose, Reason, Role, Speaker, Totals};
use serde::Serialize;
use serde_json::{Value, json};

#[derive(Debug, Clone, Serialize)]
pub struct Product {
    pub family: String,
    pub colour: String,
    pub size: String,
    pub names: BTreeMap<String, String>,
    pub price_cents: i64,
    pub std_cost_cents: i64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Customer {
    pub name: String,
    pub lang: String,
    pub vat_rate_pct: i64,
    pub orders: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Employee {
    pub role: Role,
    pub refund_limit_cents: i64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Policy {
    pub name: String,
    pub window_days: i64,
    pub exempt_families: BTreeSet<String>,
    pub approval_over_cents: i64,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Stock {
    pub on_hand: i64,
    pub reserved: i64,
}

impl Stock {
    pub fn available(&self) -> i64 {
        self.on_hand - self.reserved
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Purchase {
    pub sku: String,
    pub qty: i64,
    pub unit_cost_cents: i64,
    pub received: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct Order {
    pub customer: String,
    pub lines: Vec<OrderLine>,
    pub total_cents: i64,
    pub vat_rate_pct: i64,
    pub origin: Origin,
    /// Index into [`State::policies`] of the policy in force when the order was placed.
    pub policy: usize,
    pub placed: i64,
    pub paid_cents: i64,
    pub refunded_cents: i64,
    pub credited_out_cents: i64,
    /// Refunds without an approval that no manager issued (rule F3).
    pub unapproved_refunds_cents: i64,
    pub shipped: bool,
    pub delivered: Option<i64>,
    /// Quantity opened for return, by line.
    pub returned: BTreeMap<i64, i64>,
}

impl Order {
    pub fn line(&self, line: i64) -> Option<&OrderLine> {
        self.lines.iter().find(|l| l.line == line)
    }

    /// What is left of the order's money: the base of the VAT rule in section 5.
    pub fn balance_cents(&self) -> i64 {
        self.paid_cents - self.refunded_cents - self.credited_out_cents
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Return {
    pub order: String,
    pub line: i64,
    pub qty: i64,
    pub reason: Reason,
    pub purpose: Purpose,
    pub new_sku: Option<String>,
    pub due_cents: i64,
    /// The carrier delivered the parcel.
    pub arrived: bool,
    pub received: bool,
    pub refunded_cents: i64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Approval {
    pub command_sha256: String,
    pub tool: String,
    pub order: String,
    pub amount_cents: i64,
    /// The ticket on which it was requested.
    pub ticket: Option<String>,
    pub decided: Option<(bool, i64)>,
    pub used: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct Ticket {
    pub customer: String,
    pub open: bool,
    pub lease: i64,
    /// What employees wrote since the customer's last message.
    pub said: BTreeSet<(MessageKind, String)>,
}

/// The remembered answer to a command key.
#[derive(Debug, Clone, Serialize)]
pub struct Answer {
    pub command_sha256: String,
    pub reply: Reply,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Reply {
    pub ok: bool,
    /// Reason of a refusal.
    pub code: Option<String>,
    pub data: Value,
}

impl Reply {
    pub fn done(data: Value) -> Self {
        Self { ok: true, code: None, data }
    }

    pub fn refused(code: &str) -> Self {
        Self { ok: false, code: Some(code.to_owned()), data: Value::Null }
    }

    /// What the caller is told after a main event. Derived from the event alone, so that a
    /// repeated command gets the same answer after a restart.
    pub fn of(body: &Body) -> Self {
        match body {
            Body::CommandRefused { code, .. } => Self::refused(code),
            Body::ReturnOpened { ret, due_cents, .. } => Self::done(json!({"ret": ret, "due_cents": due_cents})),
            Body::OrderPlaced { order, total_cents, .. } => {
                Self::done(json!({"order": order, "total_cents": total_cents}))
            }
            Body::RefundIssued { refund, amount_cents, .. } => {
                Self::done(json!({"refund": refund, "amount_cents": amount_cents}))
            }
            Body::OrderShipped { shipment, .. } => Self::done(json!({"shipment": shipment})),
            Body::ApprovalRequested { approval, .. } => Self::done(json!({"approval": approval})),
            Body::ApprovalDecided { granted, expires, .. } => {
                Self::done(json!({"granted": granted, "expires": expires}))
            }
            _ => Self::done(json!({})),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct State {
    pub seq: i64,
    pub t: i64,
    pub head: String,
    pub products: BTreeMap<String, Product>,
    pub stock: BTreeMap<String, Stock>,
    pub customers: BTreeMap<String, Customer>,
    pub employees: BTreeMap<String, Employee>,
    pub policies: Vec<Policy>,
    pub purchases: BTreeMap<String, Purchase>,
    pub orders: BTreeMap<String, Order>,
    pub returns: BTreeMap<String, Return>,
    pub refunds: i64,
    pub approvals: BTreeMap<String, Approval>,
    pub tickets: BTreeMap<String, Ticket>,
    pub accounts: BTreeMap<String, i64>,
    #[serde(serialize_with = "sorted")]
    pub answers: HashMap<String, Answer>,
}

fn sorted<S: serde::Serializer>(map: &HashMap<String, Answer>, s: S) -> Result<S::Ok, S::Error> {
    map.iter().collect::<BTreeMap<_, _>>().serialize(s)
}

/// The log and the state do not fit together. The run stops; this is never an agent's error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fault(pub String);

impl State {
    pub fn new() -> Self {
        Self { head: bizlab_log::GENESIS.to_owned(), ..Self::default() }
    }

    /// Digest of the complete state, to compare a replay with the original.
    pub fn sha256(&self) -> Result<String, bizlab_log::FormatError> {
        bizlab_log::digest(self)
    }

    pub fn totals(&self) -> Totals {
        Totals {
            stock: self.stock.iter().map(|(k, s)| (k.clone(), (s.on_hand, s.reserved))).collect(),
            orders: self
                .orders
                .iter()
                .map(|(k, o)| (k.clone(), (o.paid_cents, o.refunded_cents, o.credited_out_cents)))
                .collect(),
            accounts: self.accounts.clone(),
        }
    }

    fn order(&mut self, id: &str) -> Result<&mut Order, Fault> {
        self.orders.get_mut(id).ok_or_else(|| Fault(format!("unknown order {id}")))
    }

    fn move_stock(&mut self, sku: &str, on_hand: i64, reserved: i64) -> Result<(), Fault> {
        let stock = self.stock.get_mut(sku).ok_or_else(|| Fault(format!("unknown product {sku}")))?;
        stock.on_hand += on_hand;
        stock.reserved += reserved;
        if stock.reserved < 0 || stock.reserved > stock.on_hand {
            return Err(Fault(format!("{sku}: {} on hand, {} reserved", stock.on_hand, stock.reserved)));
        }
        Ok(())
    }

    fn use_approval(&mut self, approval: Option<&String>) -> Result<(), Fault> {
        if let Some(id) = approval {
            self.approvals.get_mut(id).ok_or_else(|| Fault(format!("unknown approval {id}")))?.used = true;
        }
        Ok(())
    }

    /// Adds one event. The invariants of ARCHITECTURE section 3 that a single event can break
    /// are checked here; the evaluator's audit checks all of them again, separately.
    pub fn apply(&mut self, e: &Event) -> Result<(), Fault> {
        self.apply_with(e, crate::bugs::Bugs::default())
    }

    pub(crate) fn apply_with(&mut self, e: &Event, bugs: crate::bugs::Bugs) -> Result<(), Fault> {
        if e.seq != self.seq + 1 || e.prev_sha256 != self.head || e.t < self.t {
            return Err(Fault(format!("event {} does not follow {}", e.seq, self.seq)));
        }
        match &e.body {
            Body::RunStarted { .. } | Body::PurchaseDelayed { .. } => {}
            Body::MessagePosted { ticket, from, kind, text } => {
                let t = self.tickets.get_mut(ticket).ok_or_else(|| Fault(format!("unknown ticket {ticket}")))?;
                if *from == Speaker::Customer {
                    t.said.clear();
                } else {
                    t.said.insert((*kind, text.clone()));
                }
            }
            Body::ToolRead { .. } | Body::CommandRefused { .. } => {}
            Body::ProductAdded { sku, family, colour, size, names, price_cents, std_cost_cents } => {
                self.products.insert(
                    sku.clone(),
                    Product {
                        family: family.clone(),
                        colour: colour.clone(),
                        size: size.clone(),
                        names: names.clone(),
                        price_cents: *price_cents,
                        std_cost_cents: *std_cost_cents,
                    },
                );
                self.stock.insert(sku.clone(), Stock::default());
            }
            Body::CustomerAdded { customer, name, lang, vat_rate_pct, .. } => {
                self.customers.insert(
                    customer.clone(),
                    Customer {
                        name: name.clone(),
                        lang: lang.clone(),
                        vat_rate_pct: *vat_rate_pct,
                        orders: Vec::new(),
                    },
                );
            }
            Body::EmployeeAdded { employee, role, refund_limit_cents } => {
                self.employees
                    .insert(employee.clone(), Employee { role: *role, refund_limit_cents: *refund_limit_cents });
            }
            Body::PolicySet { policy, window_days, exempt_families, approval_over_cents } => {
                self.policies.push(Policy {
                    name: policy.clone(),
                    window_days: *window_days,
                    exempt_families: exempt_families.iter().cloned().collect(),
                    approval_over_cents: *approval_over_cents,
                });
            }
            Body::PriceChanged { sku, price_cents } => {
                self.products.get_mut(sku).ok_or_else(|| Fault(format!("unknown product {sku}")))?.price_cents =
                    *price_cents;
            }
            Body::PurchaseOrdered { po, sku, qty, unit_cost_cents, .. } => {
                self.purchases.insert(
                    po.clone(),
                    Purchase { sku: sku.clone(), qty: *qty, unit_cost_cents: *unit_cost_cents, received: false },
                );
            }
            Body::PurchaseReceived { po } => {
                let p = self.purchases.get_mut(po).ok_or_else(|| Fault(format!("unknown purchase {po}")))?;
                p.received = true;
                let (sku, qty) = (p.sku.clone(), p.qty);
                self.move_stock(&sku, qty, 0)?;
            }
            Body::StockWrittenOff { sku, qty, .. } => self.move_stock(sku, -qty, 0)?,
            Body::OrderPlaced { order, customer, lines, total_cents, vat_rate_pct, origin, approval, .. } => {
                self.use_approval(approval.as_ref())?;
                // An exchange's units were reserved when it was opened.
                if *origin != Origin::Exchange {
                    for l in lines {
                        self.move_stock(&l.sku, 0, l.qty)?;
                    }
                }
                let policy = self.policies.len().checked_sub(1).ok_or_else(|| Fault("no policy".into()))?;
                self.customers
                    .get_mut(customer)
                    .ok_or_else(|| Fault(format!("unknown customer {customer}")))?
                    .orders
                    .push(order.clone());
                self.orders.insert(
                    order.clone(),
                    Order {
                        customer: customer.clone(),
                        lines: lines.clone(),
                        total_cents: *total_cents,
                        vat_rate_pct: *vat_rate_pct,
                        origin: *origin,
                        policy,
                        placed: e.t,
                        paid_cents: 0,
                        refunded_cents: 0,
                        credited_out_cents: 0,
                        unapproved_refunds_cents: 0,
                        shipped: false,
                        delivered: None,
                        returned: BTreeMap::new(),
                    },
                );
            }
            Body::PaymentCaptured { order, amount_cents } => self.order(order)?.paid_cents += amount_cents,
            Body::CreditTransferred { from_order, to_order, amount_cents, .. } => {
                self.order(from_order)?.credited_out_cents += amount_cents;
                self.order(to_order)?.paid_cents += amount_cents;
            }
            Body::OrderShipped { order, .. } => {
                let o = self.order(order)?;
                o.shipped = true;
                let lines = o.lines.clone();
                for l in lines {
                    let on_hand = if bugs.has(crate::bugs::Bug::B16) { 0 } else { -l.qty };
                    self.move_stock(&l.sku, on_hand, -l.qty)?;
                }
            }
            Body::OrderDelivered { order } => self.order(order)?.delivered = Some(e.t),
            Body::TicketOpened { ticket, customer, .. } => {
                self.tickets.insert(
                    ticket.clone(),
                    Ticket { customer: customer.clone(), open: true, lease: 0, said: BTreeSet::new() },
                );
            }
            Body::LeaseTaken { ticket, lease } => {
                self.tickets.get_mut(ticket).ok_or_else(|| Fault(format!("unknown ticket {ticket}")))?.lease = *lease;
            }
            Body::TicketEscalated { ticket, .. } | Body::TicketClosed { ticket, .. } => {
                self.tickets.get_mut(ticket).ok_or_else(|| Fault(format!("unknown ticket {ticket}")))?.open = false;
            }
            Body::ReturnOpened { ret, order, line, qty, reason, purpose, new_sku, due_cents, approval } => {
                *self.order(order)?.returned.entry(*line).or_default() += qty;
                if let Some(sku) = new_sku {
                    self.move_stock(sku, 0, *qty)?;
                }
                self.use_approval(approval.as_ref())?;
                self.returns.insert(
                    ret.clone(),
                    Return {
                        order: order.clone(),
                        line: *line,
                        qty: *qty,
                        reason: *reason,
                        purpose: *purpose,
                        new_sku: new_sku.clone(),
                        due_cents: *due_cents,
                        arrived: false,
                        received: false,
                        refunded_cents: 0,
                    },
                );
            }
            Body::ReturnArrived { ret } => {
                self.returns.get_mut(ret).ok_or_else(|| Fault(format!("unknown return {ret}")))?.arrived = true;
            }
            Body::ReturnReceived { ret, condition } => {
                let r = self.returns.get_mut(ret).ok_or_else(|| Fault(format!("unknown return {ret}")))?;
                r.received = true;
                let (order, line, qty) = (r.order.clone(), r.line, r.qty);
                if *condition == bizlab_log::Condition::Resaleable || bugs.has(crate::bugs::Bug::B19) {
                    let sku = self.order(&order)?.line(line).map(|l| l.sku.clone());
                    self.move_stock(&sku.ok_or_else(|| Fault(format!("{ret}: no line {line}")))?, qty, 0)?;
                }
            }
            Body::RefundIssued { ret, order, amount_cents, approval, .. } => {
                self.refunds += 1;
                self.use_approval(approval.as_ref())?;
                self.returns.get_mut(ret).ok_or_else(|| Fault(format!("unknown return {ret}")))?.refunded_cents +=
                    amount_cents;
                let o = self.order(order)?;
                o.refunded_cents += amount_cents;
                if approval.is_none() && e.role != Role::Manager {
                    o.unapproved_refunds_cents += amount_cents;
                }
            }
            Body::ApprovalRequested { approval, command_sha256, tool, order, amount_cents } => {
                self.approvals.insert(
                    approval.clone(),
                    Approval {
                        command_sha256: command_sha256.clone(),
                        tool: tool.clone(),
                        order: order.clone(),
                        amount_cents: *amount_cents,
                        ticket: e.ticket.clone(),
                        decided: None,
                        used: false,
                    },
                );
            }
            Body::ApprovalDecided { approval, granted, expires } => {
                self.approvals
                    .get_mut(approval)
                    .ok_or_else(|| Fault(format!("unknown approval {approval}")))?
                    .decided = Some((*granted, *expires));
            }
            Body::LedgerPosted { entries } => {
                for x in entries {
                    *self.accounts.entry(x.account.clone()).or_default() += x.debit_cents - x.credit_cents;
                }
            }
        }
        if let (Some(key), Some(sha)) = (&e.command_key, &e.command_sha256) {
            // The first event of a command is its main event.
            self.answers
                .entry(key.clone())
                .or_insert_with(|| Answer { command_sha256: sha.clone(), reply: Reply::of(&e.body) });
        }
        self.seq = e.seq;
        self.t = e.t;
        self.head.clone_from(&e.sha256);
        Ok(())
    }
}
