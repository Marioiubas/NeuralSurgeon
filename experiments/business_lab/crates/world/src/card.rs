//! What a simulated customer knows about their own request (`BL1_REGISTRATION.md`).

use bizlab_engine::Engine;
use bizlab_engine::rng::Stream;
use bizlab_log::{Action, DAY, Goal, Reason};
use serde::Serialize;

/// Facts only. No SKU, no internal code, no policy, no expected outcome, no canary, and no
/// wording to copy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Card {
    pub episode: String,
    pub lang: String,
    pub first_name: String,
    pub habit: &'static str,
    pub action: Action,
    /// The product in the customer's language, as exactly as this customer remembers it.
    pub product: String,
    /// `None` if the customer does not have the number at hand.
    pub order: Option<String>,
    pub ordered_days_ago: i64,
    pub qty: i64,
    pub bought_qty: i64,
    pub why: Option<&'static str>,
    pub new_product: Option<String>,
}

const HABITS: [&str; 4] = ["short", "polite", "chatty", "annoyed"];

impl Card {
    /// `None` if the goal names something that does not exist.
    pub fn new(seed: u64, engine: &Engine, goal: &Goal) -> Option<Self> {
        let s = &engine.state;
        let mut rng = Stream::new(seed, &format!("card/{}", goal.episode));
        let customer = s.customers.get(&goal.customer)?;
        let order = s.orders.get(&goal.order)?;
        let line = order.line(goal.line)?;
        let name = |sku: &str| s.products.get(sku)?.names.get(&customer.lang).cloned();
        // A name is "kind, colour, size".
        let full = name(&line.sku)?;
        let known = 1 + rng.below(3) as usize;
        let product = full.split(", ").take(known).collect::<Vec<_>>().join(", ");
        Some(Self {
            episode: goal.episode.clone(),
            lang: customer.lang.clone(),
            first_name: customer.name.split(' ').next()?.to_owned(),
            habit: rng.pick(&HABITS),
            action: goal.action,
            product,
            order: rng.percent(50).then(|| goal.order.clone()),
            ordered_days_ago: (engine.now() - order.placed) / DAY,
            qty: goal.qty,
            bought_qty: line.qty,
            why: goal.reason.map(|r| match r {
                Reason::ChangedMind => "you do not want it any more; nothing is wrong with it",
                Reason::Defective => "it does not work or is damaged",
                Reason::WrongItem => "the shop sent something else than you ordered",
            }),
            new_product: match &goal.new_sku {
                Some(sku) => Some(name(sku)?),
                None => None,
            },
        })
    }
}
