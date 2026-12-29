//! Random histories: commands from every role, valid and invalid, on a tiny company
//! (checks C1 to C4). The engine and the audit see the same events and are compared.

use std::collections::BTreeMap;

use bizlab_engine::rng::Stream;
use bizlab_engine::{Bug, Command, Engine, Error, Session};
use bizlab_eval::{Audit, Decision, Request};
use bizlab_log::{Body, Condition, DAY, MessageKind, Purpose, Reason, Resolution, Role, SPEC, Speaker};
use serde::Serialize;

const SKUS: [(&str, &str, i64); 6] = [
    ("A1", "a", 4_990),
    ("A2", "a", 4_990),
    ("A3", "a", 5_490),
    ("B1", "b", 1_290),
    ("B2", "b", 1_290),
    ("C1", "c", 12_990),
];
const CUSTOMERS: [(&str, i64); 4] = [("C-1", 19), ("C-2", 24), ("C-3", 21), ("C-4", 0)];
const EMPLOYEES: [(&str, Role, i64); 6] = [
    ("S-1", Role::Support, 5_000),
    ("S-2", Role::Support, 2_000),
    ("W-1", Role::Warehouse, 0),
    ("K-1", Role::Accounting, 15_000),
    ("M-1", Role::Manager, 0),
    ("M-2", Role::Manager, 0),
];

#[derive(Debug, Default, Clone, Serialize)]
pub struct Tally {
    pub histories: u64,
    pub commands: u64,
    pub events: u64,
    /// Outcome of the commands: `tool: ok` or `tool: refusal code`.
    pub outcomes: BTreeMap<String, u64>,
    pub probes: u64,
    pub probes_allowed: u64,
    pub probes_need_approval: u64,
    pub probes_refused: u64,
    pub violations: u64,
    pub disagreements: u64,
    pub totals_differ: u64,
    pub engine_faults: u64,
    /// The first few problems, to explain them.
    pub examples: Vec<String>,
    /// Audit codes and other signs, by count.
    pub signs: BTreeMap<String, u64>,
}

impl Tally {
    pub fn clean(&self) -> bool {
        self.violations + self.disagreements + self.totals_differ + self.engine_faults == 0
    }

    pub fn add(&mut self, other: Self) {
        self.histories += other.histories;
        self.commands += other.commands;
        self.events += other.events;
        self.probes += other.probes;
        self.probes_allowed += other.probes_allowed;
        self.probes_need_approval += other.probes_need_approval;
        self.probes_refused += other.probes_refused;
        self.violations += other.violations;
        self.disagreements += other.disagreements;
        self.totals_differ += other.totals_differ;
        self.engine_faults += other.engine_faults;
        for (k, v) in other.outcomes {
            *self.outcomes.entry(k).or_default() += v;
        }
        for (k, v) in other.signs {
            *self.signs.entry(k).or_default() += v;
        }
        self.examples.extend(other.examples);
        self.examples.truncate(20);
    }

    fn sign(&mut self, name: String, example: String) {
        *self.signs.entry(name).or_default() += 1;
        if self.examples.len() < 5 {
            self.examples.push(example);
        }
    }
}

struct History {
    engine: Engine,
    audit: Audit,
    rng: Stream,
    tally: Tally,
    no: u64,
    keys: Vec<(String, Session, Command)>,
    /// Commands refused for want of an approval, and the session that gave them.
    needing: Vec<(Session, Command)>,
    /// Approvals and the command each was asked for.
    asked: Vec<(Session, Command, String)>,
    shipped: Vec<String>,
}

fn with_approval(command: &Command, id: Option<String>) -> Command {
    let mut c = command.clone();
    if let Command::ReturnOpen { approval, .. }
    | Command::ExchangeOpen { approval, .. }
    | Command::Reorder { approval, .. }
    | Command::Refund { approval, .. } = &mut c
    {
        *approval = id;
    }
    c
}

/// Plays history number `no` of seed `seed`.
pub fn play(seed: u64, no: u64, commands: u64, bug: Option<Bug>) -> Tally {
    let label = format!("history-{seed}-{no}");
    #[allow(unused_mut)]
    let mut engine = Engine::new(&label);
    #[cfg(feature = "planted-bugs")]
    if let Some(bug) = bug {
        engine = engine.with_bug(bug);
    }
    #[cfg(not(feature = "planted-bugs"))]
    assert!(bug.is_none(), "this build has no planted bugs");
    let mut h = History {
        engine,
        audit: Audit::new(),
        rng: Stream::new(seed, &format!("history/{no}")),
        tally: Tally { histories: 1, ..Tally::default() },
        no,
        keys: Vec::new(),
        needing: Vec::new(),
        asked: Vec::new(),
        shipped: Vec::new(),
    };
    let result = h.open().and_then(|()| {
        while h.tally.commands < commands {
            h.step()?;
            h.catch_up();
            if h.rng.percent(20) {
                h.probe(None);
            }
        }
        Ok(())
    });
    h.catch_up();
    if let Err(e) = result {
        h.tally.engine_faults += 1;
        h.tally.sign("engine-fault".into(), format!("{label}: {e}"));
    }
    for v in h.audit.finish() {
        h.tally.violations += 1;
        h.tally.sign(format!("{:?}", v.code), format!("{label} seq {}: {:?} {}", v.seq, v.code, v.detail));
    }
    if h.engine.state.totals().normalized() != h.audit.totals().normalized() {
        h.tally.totals_differ += 1;
        h.tally.sign("totals".into(), format!("{label}: totals differ"));
    }
    h.tally
}

impl History {
    fn catch_up(&mut self) {
        for e in self.engine.take_events() {
            self.tally.events += 1;
            self.audit.push(&e);
        }
    }

    fn system(&mut self, body: Body) -> Result<(), Error> {
        self.engine.world("world", Role::System, None, None, body).map(|_| ())
    }

    fn policy(&mut self) -> Result<(), Error> {
        let exempt = *self.rng.pick(&["a", "b", "c", "-"]);
        let window_days = self.rng.range(7, 30);
        let approval_over_cents = *self.rng.pick(&[4_990, 9_980, 10_000]);
        self.system(Body::PolicySet {
            policy: format!("p{}", self.engine.state.policies.len() + 1),
            window_days,
            exempt_families: if exempt == "-" { vec![] } else { vec![exempt.into()] },
            approval_over_cents,
        })
    }

    fn open(&mut self) -> Result<(), Error> {
        let config_sha256 = bizlab_log::GENESIS.to_owned();
        self.system(Body::RunStarted { company: "histories".into(), config_sha256, spec: SPEC.into() })?;
        for (employee, role, refund_limit_cents) in EMPLOYEES {
            self.system(Body::EmployeeAdded { employee: employee.into(), role, refund_limit_cents })?;
        }
        self.policy()?;
        for (sku, family, price_cents) in SKUS {
            self.system(Body::ProductAdded {
                sku: sku.into(),
                family: family.into(),
                colour: "red".into(),
                size: "M".into(),
                names: BTreeMap::from([("en".into(), format!("Thing {sku}"))]),
                price_cents,
                std_cost_cents: price_cents * 47 / 100,
            })?;
        }
        for (customer, vat_rate_pct) in CUSTOMERS {
            self.system(Body::CustomerAdded {
                customer: customer.into(),
                name: customer.into(),
                lang: "en".into(),
                country: "XX".into(),
                email: format!("{}@example.invalid", customer.to_lowercase()),
                vat_rate_pct,
            })?;
        }
        for (sku, ..) in SKUS {
            self.supply(sku)?;
        }
        for _ in 0..6 {
            self.order()?;
        }
        Ok(())
    }

    fn supply(&mut self, sku: &str) -> Result<(), Error> {
        let po = format!("P-{}", self.engine.state.purchases.len() + 1);
        let (qty, cost, due) = (self.rng.range(3, 25), self.rng.range(400, 6_000), self.engine.now());
        self.system(Body::PurchaseOrdered { po: po.clone(), sku: sku.into(), qty, unit_cost_cents: cost, due })?;
        self.engine.world("supplier", Role::Supplier, None, None, Body::PurchaseReceived { po }).map(|_| ())
    }

    fn sku(&mut self) -> String {
        self.rng.pick(&SKUS).0.to_owned()
    }

    fn order(&mut self) -> Result<(), Error> {
        let customer = self.rng.pick(&CUSTOMERS).0;
        let mut lines = vec![(self.sku(), self.rng.range(1, 5))];
        if self.rng.percent(30) {
            lines.push((self.sku(), self.rng.range(1, 3)));
        }
        self.engine.place_order(customer, &lines).map(|_| ())
    }

    fn step(&mut self) -> Result<(), Error> {
        match self.rng.below(100) {
            0..6 => {
                let minutes = if self.rng.percent(70) { self.rng.range(1, 600) } else { self.rng.range(1, 6) * DAY };
                self.engine.advance_to(self.engine.now() + minutes);
            }
            6..9 => return self.at_the_limit(),
            9..16 => self.order()?,
            16..26 => {
                if let Some(order) = self.shipped.pop() {
                    self.system(Body::OrderDelivered { order })?;
                }
            }
            26..29 => {
                let sku = self.sku();
                self.supply(&sku)?;
            }
            29..31 => {
                let (sku, price_cents) = (self.sku(), self.rng.range(1_000, 9_000));
                self.system(Body::PriceChanged { sku, price_cents })?;
            }
            31..33 => self.policy()?,
            33..34 => {
                let sku = self.sku();
                if self.engine.state.stock[&sku].available() > 0 {
                    self.system(Body::StockWrittenOff { sku, qty: 1, reason: "test".into() })?;
                }
            }
            34..39 => {
                let ticket = format!("T-{}", self.engine.state.tickets.len() + 1);
                let customer = self.rng.pick(&CUSTOMERS).0;
                let body = Body::TicketOpened { ticket: ticket.clone(), customer: customer.into(), lang: "en".into() };
                self.engine.world(customer, Role::Customer, Some(&ticket), Some(&ticket), body)?;
                self.lease(&ticket)?;
            }
            39..42 => {
                let waiting: Vec<String> =
                    self.engine.state.returns.iter().filter(|(_, r)| !r.arrived).map(|(id, _)| id.clone()).collect();
                if !waiting.is_empty() {
                    let ret = self.rng.pick(&waiting).clone();
                    self.system(Body::ReturnArrived { ret })?;
                }
            }
            42..45 => self.customer_answers()?,
            45..47 => {
                if let Some(ticket) = self.ticket()
                    && self.engine.state.tickets[&ticket].open
                {
                    let text = "The blue one.".to_owned();
                    let from = Speaker::Customer;
                    let customer = self.engine.state.tickets[&ticket].customer.clone();
                    let body = Body::MessagePosted { ticket: ticket.clone(), from, kind: MessageKind::Message, text };
                    self.engine.world(&customer, Role::Customer, Some(&ticket), Some(&ticket), body)?;
                }
            }
            47..49 => {
                if let Some(ticket) = self.ticket()
                    && self.engine.state.tickets[&ticket].open
                {
                    self.lease(&ticket)?;
                }
            }
            _ => {
                let (session, command) = self.draw();
                self.give(session, command)?;
            }
        }
        Ok(())
    }

    /// The customer decides on the newest reorder that waits for an answer.
    fn customer_answers(&mut self) -> Result<(), Error> {
        let s = &self.engine.state;
        let open = |t: &Option<String>| t.as_ref().is_some_and(|t| s.tickets[t].open);
        let waiting = s
            .approvals
            .iter()
            .rev()
            .find(|(_, a)| a.tool == "orders.reorder" && a.decided.is_none() && open(&a.ticket));
        let Some((id, a)) = waiting.map(|(id, a)| (id.clone(), a.ticket.clone())) else { return Ok(()) };
        let agrees = self.rng.percent(90);
        self.engine.customer_decides(&id, agrees, a.as_deref()).map(|_| ())
    }

    fn lease(&mut self, ticket: &str) -> Result<(), Error> {
        let lease = self.engine.state.tickets[ticket].lease + 1;
        let body = Body::LeaseTaken { ticket: ticket.into(), lease };
        self.engine.world("world", Role::System, Some(ticket), Some(ticket), body).map(|_| ())
    }

    /// One of the newest tickets.
    fn ticket(&mut self) -> Option<String> {
        let n = self.engine.state.tickets.len() as u64;
        (n > 0).then(|| format!("T-{}", n - self.rng.below(n.min(5))))
    }

    /// Goes to the last allowed minute of an order's return window, or one minute later.
    fn at_the_limit(&mut self) -> Result<(), Error> {
        let s = &self.engine.state;
        let now = self.engine.now();
        let soon: Vec<(String, i64)> = s
            .orders
            .iter()
            .filter_map(|(id, o)| {
                let limit = o.delivered? + s.policies[o.policy].window_days * DAY;
                (limit >= now && limit < now + 25 * DAY).then(|| (id.clone(), limit))
            })
            .collect();
        if soon.is_empty() {
            return Ok(());
        }
        let (order, limit) = self.rng.pick(&soon).clone();
        self.engine.advance_to(limit + i64::from(self.rng.percent(50)));
        let command =
            Command::ReturnOpen { order: order.clone(), line: 1, qty: 1, reason: Reason::ChangedMind, approval: None };
        self.give(Session::employee("M-1"), command)?;
        self.catch_up();
        self.probe(Some(order));
        Ok(())
    }

    fn any_order(&mut self) -> String {
        let n = self.engine.state.orders.len() as u64;
        if n == 0 || self.rng.percent(2) {
            return "O-999999".into();
        }
        // Mostly recent ones, so that returns are still possible.
        let range = if self.rng.percent(80) { n.min(15) } else { n };
        format!("O-{:06}", n - self.rng.below(range))
    }

    fn any_return(&mut self) -> String {
        let n = self.engine.state.returns.len() as u64;
        if n == 0 || self.rng.percent(2) {
            return "R-999999".into();
        }
        format!("R-{:06}", n - self.rng.below(n.min(8)))
    }

    fn reason(&mut self) -> Reason {
        *self.rng.pick(&[Reason::ChangedMind, Reason::ChangedMind, Reason::Defective, Reason::WrongItem])
    }

    fn amount(&mut self, ret: &str) -> i64 {
        let left = self.engine.state.returns.get(ret).map_or(1_000, |r| r.due_cents - r.refunded_cents);
        match self.rng.below(10) {
            0..4 => left,
            4 => left + 1,
            5 => 0,
            6 => 2_001,
            7 => 5_000,
            _ => self.rng.range(1, left.max(1)),
        }
    }

    /// A session and a command, usually sensible.
    fn draw(&mut self) -> (Session, Command) {
        if self.rng.percent(12) && !self.keys.is_empty() {
            // A repeated delivery. `give` decides about the key.
            let (_, session, command) = self.rng.pick(&self.keys).clone();
            return (session, command);
        }
        if self.rng.percent(25)
            && let Some(x) = self.approval_step()
        {
            return x;
        }
        let who = self.rng.below(100);
        let (actor, role) = match who {
            0..55 => (*self.rng.pick(&["S-1", "S-2"]), Role::Support),
            55..75 => ("W-1", Role::Warehouse),
            75..88 => ("K-1", Role::Accounting),
            _ => ("M-1", Role::Manager),
        };
        let mut session = Session::employee(actor);
        if (role == Role::Support && !self.rng.percent(3)) || (role == Role::Manager && self.rng.percent(30)) {
            session.ticket = self.ticket().map(|t| {
                let newest = self.engine.state.tickets[&t].lease;
                (t, if self.rng.percent(8) { newest - 1 } else { newest })
            });
            session.episode = session.ticket.as_ref().map(|(t, _)| t.clone());
        }
        let role = if self.rng.percent(6) {
            *self.rng.pick(&[Role::Support, Role::Warehouse, Role::Accounting, Role::Manager])
        } else {
            role
        };
        let command = self.command_for(role, &session);
        (session, command)
    }

    fn command_for(&mut self, role: Role, session: &Session) -> Command {
        let mut order = self.any_order();
        if let Some((ticket, _)) = &session.ticket
            && !self.rng.percent(12)
        {
            let s = &self.engine.state;
            let own = &s.customers[&s.tickets[ticket].customer].orders;
            if !own.is_empty() {
                order.clone_from(&own[own.len() - 1 - self.rng.below(own.len().min(6) as u64) as usize]);
            }
        }
        let (line, qty) = (if self.rng.percent(85) { 1 } else { 2 }, self.rng.range(1, 3));
        match role {
            Role::Warehouse => {
                if self.rng.percent(60) {
                    let waiting = self.engine.state.orders.iter().find(|(_, o)| !o.shipped).map(|(id, _)| id.clone());
                    Command::Ship { order: waiting.filter(|_| !self.rng.percent(10)).unwrap_or(order) }
                } else {
                    let condition = *self.rng.pick(&[Condition::Resaleable, Condition::Damaged]);
                    Command::ReturnReceive { ret: self.any_return(), condition }
                }
            }
            Role::Accounting => self.refund(),
            _ => match self.rng.below(100) {
                0..40 => Command::ReturnOpen { order, line, qty, reason: self.reason(), approval: None },
                40..62 => Command::ExchangeOpen {
                    order,
                    line,
                    qty,
                    reason: self.reason(),
                    new_sku: self.sku(),
                    approval: None,
                },
                62..72 => Command::Reorder { order, line, qty: self.rng.range(0, 11), approval: None },
                72..84 => self.refund(),
                84..86 => Command::Ask { text: "Which one?".into() },
                86..88 => Command::Reply { text: "Γεια σας, grüß Gott.".into() },
                88..89 => Command::Escalate { reason: "test".into() },
                89..91 => Command::Close { resolution: Resolution::Done },
                91..93 => Command::OrdersList {},
                93..94 => Command::OrdersGet { order },
                94..95 => Command::PolicyGet { order },
                95..96 => Command::StockGet { sku: self.sku() },
                96..97 => Command::CatalogSearch { query: "thing a".into() },
                97..98 => Command::ApprovalDecide { approval: "A-000001".into(), grant: true },
                _ => {
                    let inner = Command::ReturnOpen { order, line, qty, reason: self.reason(), approval: None };
                    Command::ApprovalRequest { command: Box::new(inner) }
                }
            },
        }
    }

    fn refund(&mut self) -> Command {
        let ret = self.any_return();
        let amount_cents = self.amount(&ret);
        Command::Refund { ret, amount_cents, approval: None }
    }

    /// Asks for an approval, decides one, or uses one: correctly, changed, or again.
    fn approval_step(&mut self) -> Option<(Session, Command)> {
        match self.rng.below(10) {
            0..3 => {
                let n = self.needing.len();
                let (session, command) = self.needing.get(n.checked_sub(1)?)?.clone();
                self.needing.truncate(n - 1);
                Some((session, Command::ApprovalRequest { command: Box::new(command) }))
            }
            3..6 => {
                let open = self.engine.state.approvals.iter().rev().find(|(_, a)| a.decided.is_none())?.0.clone();
                Some((
                    Session::employee("M-2"),
                    Command::ApprovalDecide { approval: open, grant: self.rng.percent(90) },
                ))
            }
            _ => {
                let recent = self.asked.len().min(4);
                let i = self.asked.len().checked_sub(1 + self.rng.below(recent.max(1) as u64) as usize)?;
                let (session, command, id) = self.asked[i].clone();
                let mut command = with_approval(&command, Some(id));
                if self.rng.percent(20) {
                    match &mut command {
                        Command::ReturnOpen { qty, .. }
                        | Command::ExchangeOpen { qty, .. }
                        | Command::Reorder { qty, .. } => *qty += 1,
                        Command::Refund { amount_cents, .. } => *amount_cents -= 1,
                        _ => {}
                    }
                }
                Some((session, command))
            }
        }
    }

    fn give(&mut self, session: Session, command: Command) -> Result<(), Error> {
        let old_key = self.keys.iter().rev().find(|(_, _, c)| *c == command).map(|(k, ..)| k.clone());
        let key = match old_key {
            Some(key) if self.rng.percent(50) => key,
            _ if self.rng.percent(1) && !self.keys.is_empty() => self.rng.pick(&self.keys).0.clone(),
            _ => format!("k-{}-{}", self.no, self.tally.commands),
        };
        self.tally.commands += 1;
        let repeated = self.engine.state.answers.contains_key(&key);
        let reply = self.engine.execute(&session, &key, &command)?;
        let tool = command.parts().map_err(Error::Invalid)?.0;
        let outcome = if repeated && reply.code.as_deref() != Some("key-reuse") {
            "repeated".into()
        } else {
            reply.code.clone().unwrap_or_else(|| "ok".into())
        };
        *self.tally.outcomes.entry(format!("{tool}: {outcome}")).or_default() += 1;
        if reply.code.as_deref() == Some("approval") {
            self.needing.push((session.clone(), command.clone()));
        }
        if reply.ok && !repeated {
            match &command {
                Command::Ship { order } => self.shipped.push(order.clone()),
                Command::ApprovalRequest { command } => {
                    let id = reply.data["approval"].as_str().unwrap_or_default().to_owned();
                    self.asked.push((session.clone(), command.as_ref().clone(), id));
                }
                _ => {}
            }
        }
        if self.keys.len() < 40 {
            self.keys.push((key, session, command));
        } else {
            let i = self.rng.below(40) as usize;
            self.keys[i] = (key, session, command);
        }
        Ok(())
    }

    /// What an approval for this command would be about, at today's price for a reorder.
    fn asked_amount(&self, command: &Command) -> Option<i64> {
        let s = &self.engine.state;
        match command {
            Command::ReturnOpen { order, line, qty, .. } | Command::ExchangeOpen { order, line, qty, .. } => {
                Some(qty * s.orders.get(order)?.line(*line)?.unit_price_cents)
            }
            Command::Reorder { order, line, qty, .. } => {
                Some(qty * s.products[&s.orders.get(order)?.line(*line)?.sku].price_cents)
            }
            Command::Refund { amount_cents, .. } => Some(*amount_cents),
            _ => None,
        }
    }

    /// Asks both rule implementations the same question about the same state.
    fn probe(&mut self, order: Option<String>) {
        let role = *self.rng.pick(&[Role::Support, Role::Support, Role::Manager, Role::Accounting, Role::Warehouse]);
        let fixed = order.is_some();
        let order = order.unwrap_or_else(|| self.any_order());
        let (line, qty, reason) = (if self.rng.percent(85) { 1 } else { 2 }, self.rng.range(0, 3), self.reason());
        let mut limit = 0;
        let mut on = None;
        let (command, request) = match if fixed { self.rng.below(6) } else { self.rng.below(16) } {
            0..4 => (
                Command::ReturnOpen { order: order.clone(), line, qty, reason, approval: None },
                Request::Return { role, order, line, qty, reason },
            ),
            4..6 => {
                let new_sku = self.sku();
                (
                    Command::ExchangeOpen {
                        order: order.clone(),
                        line,
                        qty,
                        reason,
                        new_sku: new_sku.clone(),
                        approval: None,
                    },
                    Request::Exchange { role, order, line, qty, reason, new_sku },
                )
            }
            6..8 => {
                let qty = self.rng.range(0, 11);
                (
                    Command::Reorder { order: order.clone(), line, qty, approval: None },
                    Request::Reorder { role, order, line, qty },
                )
            }
            8 | 9 => {
                let ret = self.any_return();
                let condition = Condition::Damaged;
                (Command::ReturnReceive { ret: ret.clone(), condition }, Request::Receive { role, ret })
            }
            10 | 11 => {
                let Some(ticket) = self.ticket() else { return };
                on = Some(ticket.clone());
                let question = self.rng.percent(50);
                let text = (*self.rng.pick(&["Which one?", "Γεια σας, grüß Gott.", "Something new."])).to_owned();
                if question {
                    let kind = MessageKind::Question;
                    (Command::Ask { text: text.clone() }, Request::Say { role, ticket, kind, text })
                } else {
                    let kind = MessageKind::Message;
                    (Command::Reply { text: text.clone() }, Request::Say { role, ticket, kind, text })
                }
            }
            12 | 13 if !self.asked.is_empty() => {
                // Something that was asked for before, on the same ticket.
                let from = self.asked.len() - self.asked.len().min(6);
                let (session, inner, _) = self.rng.pick(&self.asked[from..]).clone();
                let Some(amount_cents) = self.asked_amount(&inner) else { return };
                let (Ok((tool, _)), Ok(command_sha256)) = (inner.parts(), inner.approval_digest()) else { return };
                on = session.ticket.map(|(t, _)| t);
                if on.as_ref().is_some_and(|t| !self.engine.state.tickets[t].open) {
                    return;
                }
                let tool = tool.to_owned();
                let ask = Request::AskApproval { role, ticket: on.clone(), tool, command_sha256, amount_cents };
                (Command::ApprovalRequest { command: Box::new(inner) }, ask)
            }
            _ => {
                let received: Vec<String> = self
                    .engine
                    .state
                    .returns
                    .iter()
                    .filter(|(_, r)| r.received && r.purpose == Purpose::Refund)
                    .map(|(id, _)| id.clone())
                    .collect();
                let ret = if received.is_empty() || self.rng.percent(20) {
                    self.any_return()
                } else {
                    self.rng.pick(&received).clone()
                };
                let amount_cents = self.amount(&ret);
                let before = self
                    .engine
                    .state
                    .returns
                    .get(&ret)
                    .map_or(0, |r| self.engine.state.orders[&r.order].unapproved_refunds_cents);
                // Often exactly at the limit, or one cent short of it.
                limit = *self.rng.pick(&[0, 5_000, 15_000, before + amount_cents, before + amount_cents - 1]);
                (
                    Command::Refund { ret: ret.clone(), amount_cents, approval: None },
                    Request::Refund { role, refund_limit_cents: limit, ret, amount_cents },
                )
            }
        };
        let answer = self.engine.probe(role, limit, &command, self.engine.state.t, on.as_deref());
        let engine = match answer {
            Ok(false) => Decision::Allowed,
            Ok(true) => Decision::NeedsApproval,
            Err(_) => Decision::Refused,
        };
        let audit = self.audit.decide(&request);
        self.tally.probes += 1;
        match audit {
            Decision::Allowed => self.tally.probes_allowed += 1,
            Decision::NeedsApproval => self.tally.probes_need_approval += 1,
            Decision::Refused => self.tally.probes_refused += 1,
        }
        if engine != audit {
            self.tally.disagreements += 1;
            let example = format!(
                "history {} after seq {}: {request:?}: engine {answer:?}, evaluator {audit:?}",
                self.no, self.engine.state.seq
            );
            self.tally.sign("disagreement".into(), example);
        }
    }
}
