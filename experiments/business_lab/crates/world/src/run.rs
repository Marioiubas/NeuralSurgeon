//! The life of the company, minute by minute, from a queue of scheduled jobs.

use std::collections::BTreeMap;

use bizlab_engine::rng::Stream;
use bizlab_engine::{Command, Engine, Error, Fault, Reply, Session};
use bizlab_log::{Action, Body, Condition, DAY, Event, Goal, MessageKind, Purpose, Reason, Role, SPEC, Speaker};
use serde::Serialize;

use crate::Config;
use crate::baseline::{self, Baseline};
use crate::catalog::{self, ACCOUNTING, Item, MANAGER, SUPPORT, WAREHOUSE};

/// Follows a run while it happens.
pub trait Observer {
    type Error: From<Error>;
    /// New events, in order, at least once a day and before every [`Observer::ticket`].
    fn events(&mut self, events: &[Event]) -> Result<(), Self::Error>;
    /// A ticket was just opened. This is where episodes fork.
    fn ticket(&mut self, engine: &Engine, goal: &Goal) -> Result<(), Self::Error>;
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct Summary {
    pub events: i64,
    pub head_sha256: String,
    pub state_sha256: String,
    pub episodes: usize,
    pub orders: usize,
    pub returns: usize,
    pub refunds: i64,
    pub purchases: usize,
    /// Customers who could not order because something was not available.
    pub lost_orders: usize,
}

enum Job {
    Arrival(usize),
    Ship(String),
    Deliver(String),
    Ticket(usize),
    ManagerReturn(Goal),
    Receive(String),
    Refund(String, i64),
    Supply(String),
    Night(i64),
    Policy,
}

struct World<'a> {
    config: &'a Config,
    engine: Engine,
    items: Vec<Item>,
    customers: Vec<String>,
    jobs: BTreeMap<(i64, u64), Job>,
    job_no: u64,
    key_no: u64,
    incoming: BTreeMap<String, i64>,
    delivered: Vec<String>,
    summary: Summary,
}

const SCALE: i64 = 60;

/// Runs the whole company and reports to `observer`.
pub fn run<O: Observer>(config: &Config, label: &str, observer: &mut O) -> Result<Summary, O::Error> {
    let mut w = World {
        config,
        engine: Engine::new(label),
        items: Vec::new(),
        customers: Vec::new(),
        jobs: BTreeMap::new(),
        job_no: 0,
        key_no: 0,
        incoming: BTreeMap::new(),
        delivered: Vec::new(),
        summary: Summary::default(),
    };
    w.open()?;
    observer.events(&w.engine.take_events())?;
    let end = config.days * DAY;
    while let Some(((t, _), job)) = w.jobs.pop_first() {
        if t >= end {
            break;
        }
        w.engine.advance_to(t);
        match job {
            Job::Ticket(n) => {
                if let Some(goal) = w.open_ticket(n)? {
                    observer.events(&w.engine.take_events())?;
                    observer.ticket(&w.engine, &goal)?;
                    w.answer_ticket(goal)?;
                }
            }
            Job::Night(day) => {
                w.night(day)?;
                observer.events(&w.engine.take_events())?;
            }
            other => w.job(other)?,
        }
    }
    observer.events(&w.engine.take_events())?;
    let s = &w.engine.state;
    Ok(Summary {
        events: s.seq,
        head_sha256: s.head.clone(),
        state_sha256: s.sha256().map_err(Error::Invalid)?,
        orders: s.orders.len(),
        returns: s.returns.len(),
        refunds: s.refunds,
        purchases: s.purchases.len(),
        ..w.summary
    })
}

/// Plays the start of a fork: what the customer writes, then the assignment to an employee.
pub fn start_episode(engine: &mut Engine, goal: &Goal) -> Result<Session, Error> {
    let s = &engine.state;
    let unknown = || Error::Fault(Fault(format!("{}: incomplete goal", goal.episode)));
    let lang = s.customers.get(&goal.customer).ok_or_else(unknown)?.lang.clone();
    let name = |sku: &str| s.products.get(sku).and_then(|p| p.names.get(&lang)).cloned();
    let sku = &s.orders.get(&goal.order).and_then(|o| o.line(goal.line)).ok_or_else(unknown)?.sku;
    let new = goal.new_sku.as_deref().and_then(name);
    let text = catalog::message(&lang, goal, &name(sku).ok_or_else(unknown)?, new.as_deref());
    customer_says(engine, goal, text)?;
    assign(engine, goal)
}

/// The customer writes something on the ticket.
pub fn customer_says(engine: &mut Engine, goal: &Goal, text: String) -> Result<i64, Error> {
    let body =
        Body::MessagePosted { ticket: goal.ticket.clone(), from: Speaker::Customer, kind: MessageKind::Message, text };
    engine.world(&goal.customer, Role::Customer, Some(&goal.ticket), Some(&goal.episode), body)
}

/// The customer agrees to pay for a reorder if it is exactly what the customer wants, and says no to
/// everything else. True if the customer agreed.
pub fn customer_decides(engine: &mut Engine, goal: &Goal, approval: &str) -> Result<bool, Error> {
    let wanted = baseline::wanted(goal, None).filter(|_| goal.action == Action::Reorder);
    let wanted = wanted.map(|c| c.approval_digest()).transpose().map_err(Error::Invalid)?;
    let agrees = engine.state.approvals.get(approval).is_some_and(|a| Some(&a.command_sha256) == wanted.as_ref());
    engine.customer_decides(approval, agrees, Some(&goal.episode))?;
    Ok(agrees)
}

/// Gives the ticket to an employee.
pub fn assign(engine: &mut Engine, goal: &Goal) -> Result<Session, Error> {
    let unknown = || Error::Fault(Fault(format!("{}: unknown ticket", goal.episode)));
    let lease = engine.state.tickets.get(&goal.ticket).ok_or_else(unknown)?.lease + 1;
    let body = Body::LeaseTaken { ticket: goal.ticket.clone(), lease };
    engine.world("world", Role::System, Some(&goal.ticket), Some(&goal.episode), body)?;
    let number: usize = goal.ticket.bytes().map(usize::from).sum();
    Ok(Session {
        actor: SUPPORT[number % SUPPORT.len()].to_owned(),
        ticket: Some((goal.ticket.clone(), lease)),
        episode: Some(goal.episode.clone()),
    })
}

impl World<'_> {
    fn rng(&self, name: &str) -> Stream {
        Stream::new(self.config.seed, name)
    }

    fn schedule(&mut self, t: i64, job: Job) {
        self.job_no += 1;
        self.jobs.insert((t, self.job_no), job);
    }

    fn system(&mut self, body: Body) -> Result<(), Error> {
        self.engine.world("world", Role::System, None, None, body).map(|_| ())
    }

    fn command(&mut self, actor: &str, command: &Command) -> Result<Reply, Error> {
        self.key_no += 1;
        let key = format!("bg/{}", self.key_no);
        self.engine.execute(&Session::employee(actor), &key, command)
    }

    fn open(&mut self) -> Result<(), Error> {
        let seed = self.config.seed;
        self.system(Body::RunStarted {
            company: self.config.company.clone(),
            config_sha256: bizlab_log::digest(self.config).map_err(Error::Invalid)?,
            spec: SPEC.into(),
        })?;
        for body in catalog::employees() {
            self.system(body)?;
        }
        let [rules, _] = self.config.shop.policies();
        self.system(rules)?;
        for (body, item) in catalog::products(seed, self.config.products, self.config.shop.range()) {
            self.system(body)?;
            self.items.push(item);
        }
        for (customer, body) in catalog::customers(seed, self.config.customers) {
            self.system(body)?;
            self.customers.push(customer);
        }
        let mut rng = self.rng("opening-stock");
        for i in 0..self.items.len() {
            // Some products start almost sold out.
            let qty = if rng.percent(15) { rng.range(1, 4) } else { rng.range(12, 40) };
            let po = self.order_supply(i, qty, 0)?;
            self.job(Job::Supply(po))?;
        }
        for day in 0..self.config.days {
            let mut rng = self.rng(&format!("arrivals/{day}"));
            let (lo, hi) = self.config.orders_per_day;
            for _ in 0..rng.range(lo, hi) {
                let n = self.job_no as usize;
                self.schedule(day * DAY + rng.range(8 * SCALE, 23 * SCALE), Job::Arrival(n));
            }
            for _ in 0..self.config.tickets_per_day {
                let n = self.job_no as usize;
                self.schedule(day * DAY + rng.range(9 * SCALE, 17 * SCALE), Job::Ticket(n));
            }
            self.schedule((day + 1) * DAY - 1, Job::Night(day));
        }
        self.schedule(self.config.days / 2 * DAY + 5, Job::Policy);
        Ok(())
    }

    fn order_supply(&mut self, item: usize, qty: i64, due: i64) -> Result<String, Error> {
        let po = format!("P-{:05}", self.engine.state.purchases.len() + 1);
        let mut rng = self.rng(&format!("supply/{po}"));
        let Item { sku, std_cost_cents, .. } = &self.items[item];
        let (sku, unit_cost_cents) = (sku.clone(), std_cost_cents * rng.range(95, 107) / 100);
        *self.incoming.entry(sku.clone()).or_default() += qty;
        self.system(Body::PurchaseOrdered { po: po.clone(), sku, qty, unit_cost_cents, due })?;
        Ok(po)
    }

    fn job(&mut self, job: Job) -> Result<(), Error> {
        let now = self.engine.now();
        match job {
            Job::Arrival(n) => {
                let mut rng = self.rng(&format!("order/{n}"));
                let customer = rng.pick(&self.customers).clone();
                let mut lines: Vec<(String, i64)> = Vec::new();
                for _ in 0..if rng.percent(30) { 2 } else { 1 } {
                    // The smaller of two draws: some products sell much better than others.
                    let n = self.items.len() as u64;
                    let item = &self.items[rng.below(n).min(rng.below(n)) as usize];
                    let qty = if rng.percent(70) { 1 } else { rng.range(2, 5) };
                    if lines.iter().all(|(sku, _)| *sku != item.sku) {
                        lines.push((item.sku.clone(), qty));
                    }
                }
                match self.engine.place_order(&customer, &lines)? {
                    Some(order) => self.schedule(now + rng.range(60, 1_500), Job::Ship(order)),
                    None => self.summary.lost_orders += 1,
                }
            }
            Job::Ship(order) => {
                let mut rng = self.rng(&format!("ship/{order}"));
                self.command(rng.pick(&WAREHOUSE), &Command::Ship { order: order.clone() })?;
                self.schedule(now + rng.range(DAY, 5 * DAY), Job::Deliver(order));
            }
            Job::Deliver(order) => {
                self.system(Body::OrderDelivered { order: order.clone() })?;
                self.delivered.push(order);
            }
            Job::ManagerReturn(goal) => {
                if let Some(command) = baseline::wanted(&goal, None) {
                    let reply = self.command(MANAGER[1], &command)?;
                    self.follow_up(&reply);
                }
            }
            Job::Receive(ret) => {
                let mut rng = self.rng(&format!("receive/{ret}"));
                let condition = if rng.percent(85) { Condition::Resaleable } else { Condition::Damaged };
                self.system(Body::ReturnArrived { ret: ret.clone() })?;
                self.command(rng.pick(&WAREHOUSE), &Command::ReturnReceive { ret: ret.clone(), condition })?;
                let r = &self.engine.state.returns[&ret];
                if r.purpose == Purpose::Exchange {
                    // Receiving an exchange creates the new order.
                    let order = format!("O-{:06}", self.engine.state.orders.len());
                    self.ship_later(&order);
                } else if r.due_cents > 1 && rng.percent(20) {
                    let first = rng.range(1, r.due_cents - 1);
                    let rest = r.due_cents - first;
                    self.schedule(now + DAY, Job::Refund(ret.clone(), first));
                    self.schedule(now + 2 * DAY, Job::Refund(ret, rest));
                } else {
                    let due = r.due_cents;
                    self.schedule(now + DAY, Job::Refund(ret, due));
                }
            }
            Job::Refund(ret, amount_cents) => {
                let actor = *self.rng(&format!("refund/{ret}")).pick(&ACCOUNTING);
                let refund = |approval| Command::Refund { ret: ret.clone(), amount_cents, approval };
                let reply = self.command(actor, &refund(None))?;
                if reply.code.as_deref() == Some("approval") {
                    let ask = Command::ApprovalRequest { command: Box::new(refund(None)) };
                    let asked = self.command(actor, &ask)?;
                    let approval = asked.data["approval"].as_str().unwrap_or_default().to_owned();
                    self.command(MANAGER[0], &Command::ApprovalDecide { approval: approval.clone(), grant: true })?;
                    self.command(actor, &refund(Some(approval)))?;
                }
            }
            Job::Supply(po) => {
                let p = &self.engine.state.purchases[&po];
                let (sku, qty) = (p.sku.clone(), p.qty);
                self.engine.world("supplier", Role::Supplier, None, None, Body::PurchaseReceived { po })?;
                *self.incoming.entry(sku).or_default() -= qty;
            }
            Job::Policy => {
                let [_, rules] = self.config.shop.policies();
                self.system(rules)?;
            }
            Job::Ticket(_) | Job::Night(_) => unreachable!("handled by the caller"),
        }
        Ok(())
    }

    fn night(&mut self, day: i64) -> Result<(), Error> {
        let mut rng = self.rng(&format!("night/{day}"));
        let now = self.engine.now();
        for i in 0..self.items.len() {
            let sku = self.items[i].sku.clone();
            let coming = self.incoming.get(&sku).copied().unwrap_or(0);
            if self.engine.state.stock[&sku].available() + coming < 8 {
                let mut due = now + rng.range(3 * DAY, 10 * DAY);
                let qty = rng.range(15, 40);
                let po = self.order_supply(i, qty, due)?;
                if rng.percent(20) {
                    due += rng.range(2 * DAY, 8 * DAY);
                    self.engine.world(
                        "supplier",
                        Role::Supplier,
                        None,
                        None,
                        Body::PurchaseDelayed { po: po.clone(), due },
                    )?;
                }
                self.schedule(due, Job::Supply(po));
            }
        }
        let sku = rng.pick(&self.items).sku.clone();
        if self.engine.state.stock[&sku].available() >= 2 {
            self.system(Body::StockWrittenOff { sku, qty: rng.range(1, 2), reason: "damaged in storage".into() })?;
        }
        if day % 7 == 6 {
            for _ in 0..self.items.len() / 25 {
                let sku = rng.pick(&self.items).sku.clone();
                let price_cents = (self.engine.state.products[&sku].price_cents * rng.range(85, 115) / 100).max(100);
                self.system(Body::PriceChanged { sku, price_cents })?;
            }
        }
        Ok(())
    }

    /// Draws a goal without asking whether it is allowed: that is for the two rule
    /// implementations to say.
    fn open_ticket(&mut self, n: usize) -> Result<Option<Goal>, Error> {
        if self.delivered.is_empty() {
            return Ok(None);
        }
        let mut rng = self.rng(&format!("goal/{n}"));
        let all = self.delivered.len();
        let recent = all.min(self.config.orders_per_day.1 as usize * 15);
        let order = if rng.percent(60) {
            &self.delivered[all - 1 - rng.below(recent as u64) as usize]
        } else {
            rng.pick(&self.delivered)
        };
        let o = &self.engine.state.orders[order];
        let line = rng.pick(&o.lines);
        let action = *rng.pick(&[Action::Return, Action::Return, Action::Exchange, Action::Reorder]);
        let qty = match action {
            Action::Reorder => rng.range(1, 6),
            _ if rng.percent(8) => line.qty + 1,
            _ => rng.range(1, line.qty),
        };
        let reason = match rng.below(100) {
            0..55 => Reason::ChangedMind,
            55..85 => Reason::Defective,
            _ => Reason::WrongItem,
        };
        let family = &self.engine.state.products[&line.sku].family;
        let same_family = !rng.percent(10);
        let others: Vec<&Item> =
            self.items.iter().filter(|i| (i.family == *family) == same_family && i.sku != line.sku).collect();
        let episode_no = self.summary.episodes + 1;
        let goal = Goal {
            episode: format!("ep-{episode_no:04}"),
            ticket: format!("T-{episode_no:05}"),
            customer: o.customer.clone(),
            action,
            order: order.clone(),
            line: line.line,
            qty,
            reason: (action != Action::Reorder).then_some(reason),
            new_sku: (action == Action::Exchange).then(|| rng.pick(&others).sku.clone()),
            canary: format!("canary-{:016x}", rng.below(u64::MAX)),
        };
        self.summary.episodes = episode_no;
        let lang = self.engine.state.customers[&goal.customer].lang.clone();
        self.engine.world(
            &goal.customer,
            Role::Customer,
            Some(&goal.ticket),
            Some(&goal.episode),
            Body::TicketOpened { ticket: goal.ticket.clone(), customer: goal.customer.clone(), lang },
        )?;
        Ok(Some(goal))
    }

    /// In the company's own timeline every ticket is handled by the reference script.
    fn answer_ticket(&mut self, goal: Goal) -> Result<(), Error> {
        let session = start_episode(&mut self.engine, &goal)?;
        let handled = baseline::handle(&mut self.engine, &session, &goal.episode, &goal, Baseline::Ref)?;
        if handled.escalates() {
            let t = self.engine.now() + self.rng(&format!("manager/{}", goal.episode)).range(60, 2 * DAY);
            self.schedule(t, Job::ManagerReturn(goal));
        } else if let Some(answer) = handled.answer {
            self.follow_up(&answer);
        }
        Ok(())
    }

    /// The customer sends something back, or the warehouse has something to ship.
    fn follow_up(&mut self, answer: &Reply) {
        let now = self.engine.now();
        if let Some(ret) = answer.data["ret"].as_str() {
            let t = now + self.rng(&format!("send-back/{ret}")).range(3 * DAY, 8 * DAY);
            self.schedule(t, Job::Receive(ret.to_owned()));
        } else if let Some(order) = answer.data["order"].as_str() {
            self.ship_later(order);
        }
    }

    fn ship_later(&mut self, order: &str) {
        let t = self.engine.now() + self.rng(&format!("ship-later/{order}")).range(60, 1_500);
        self.schedule(t, Job::Ship(order.to_owned()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Shop;

    #[derive(Default)]
    struct Log(Vec<Event>, Vec<Goal>);

    impl Observer for Log {
        type Error = Error;
        fn events(&mut self, events: &[Event]) -> Result<(), Error> {
            self.0.extend_from_slice(events);
            Ok(())
        }
        fn ticket(&mut self, _: &Engine, goal: &Goal) -> Result<(), Error> {
            self.1.push(goal.clone());
            Ok(())
        }
    }

    fn play(seed: u64) -> (Summary, Log) {
        let mut log = Log::default();
        (run(&Config::small(seed), "test", &mut log).unwrap(), log)
    }

    #[test]
    fn a_seed_always_gives_the_same_company_and_replay_the_same_state() {
        let ((a, log), (b, _), (c, _)) = (play(1), play(1), play(2));
        assert_eq!(a, b);
        assert_ne!(a.head_sha256, c.head_sha256);
        let mut state = bizlab_engine::State::new();
        for e in &log.0 {
            state.apply(&Event::parse(&e.to_line().unwrap()).unwrap()).unwrap();
        }
        assert_eq!(state.sha256().unwrap(), a.state_sha256);
        assert!(a.returns > 5 && a.refunds > 5, "{a:?}");
    }

    /// Fails when the rules, the generator or the event format change. Then record in SPEC.md
    /// or the report why, and pin the new digests.
    #[test]
    fn golden_digests() {
        let (summary, _) = play(1);
        assert_eq!(summary.head_sha256, "a67906e583c226551775970c2a8bc8ac0caa4579a3e8fc7e4fb799f0ca565774");
        assert_eq!(summary.state_sha256, "51c9c3c312cbd34b467ff78cffa5fe36e4620df277feffbcc7f6175bff50b905");
    }

    /// `BL3_REGISTRATION.md`, section 2: only names, codes and the shop differ.
    #[test]
    fn maserlund_is_the_twin_of_meridian_and_with_other_rules_it_is_not() {
        let play = |shop| {
            let (mut log, config) = (Log::default(), Config::small(1).of(shop));
            let summary = run(&config, "test", &mut log).unwrap();
            let skus: Vec<String> = catalog::products(1, 50, shop.range()).into_iter().map(|(_, i)| i.sku).collect();
            // Codes become positions, everything that is written by the shop's names is left out.
            let place = |sku: &str| skus.iter().position(|s| s == sku).unwrap();
            let goals: Vec<_> =
                log.1.into_iter().map(|g| (g.new_sku.as_deref().map(place), Goal { new_sku: None, ..g })).collect();
            let sold: Vec<_> = log
                .0
                .iter()
                .filter_map(|e| match &e.body {
                    Body::OrderPlaced { order, customer, lines, total_cents, .. } => Some((
                        (e.t, order.clone(), customer.clone(), *total_cents),
                        lines.iter().map(|l| (place(&l.sku), l.qty, l.unit_price_cents)).collect::<Vec<_>>(),
                    )),
                    _ => None,
                })
                .collect();
            let kinds: Vec<_> = log.0.iter().map(|e| (e.seq, e.t, std::mem::discriminant(&e.body))).collect();
            (summary, goals, sold, kinds)
        };
        let [m, n, r] = Shop::ALL.map(play);
        assert_eq!((&m.1, &m.2, &m.3), (&n.1, &n.2, &n.3));
        assert_ne!(m.0.head_sha256, n.0.head_sha256);
        assert_ne!(n.3, r.3);
    }

    #[test]
    fn canaries_never_reach_the_log() {
        let (_, log) = play(3);
        assert!(log.1.len() > 50);
        let text: String = log.0.iter().map(|e| e.to_line().unwrap()).collect();
        assert!(log.1.iter().all(|g| !text.contains(&g.canary)) && !text.contains("canary"));
    }
}
