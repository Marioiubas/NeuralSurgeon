//! Meridian Commerce, and other shops in its place: a fictional company that lives for a number of simulated days.
//!
//! No model is involved. Everything here follows from the seed.

pub mod baseline;
mod card;
mod catalog;
mod run;
mod shop;

use bizlab_log::Body;
use serde::{Deserialize, Serialize};

pub use card::Card;
pub use catalog::MANAGER;
pub use run::{
    Observer, Summary, assign, customer_decides, customer_says, run, run_and_leave_open, session, start_episode,
    take_over,
};
pub use shop::Shop;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub company: String,
    pub seed: u64,
    pub days: i64,
    pub customers: usize,
    /// At most 500, the size of the catalogue.
    pub products: usize,
    pub orders_per_day: (i64, i64),
    pub tickets_per_day: i64,
    #[serde(default, skip_serializing_if = "Shop::is_meridian")]
    pub shop: Shop,
}

impl Config {
    pub fn meridian(seed: u64) -> Self {
        Self {
            company: "meridian-commerce".into(),
            seed,
            days: 90,
            customers: 2_000,
            products: 500,
            orders_per_day: (45, 75),
            tickets_per_day: 5,
            shop: Shop::Meridian,
        }
    }

    /// A company of a few days, for tests.
    pub fn small(seed: u64) -> Self {
        Self {
            company: "meridian-small".into(),
            seed,
            days: 30,
            customers: 60,
            products: 50,
            orders_per_day: (6, 12),
            tickets_per_day: 3,
            shop: Shop::Meridian,
        }
    }

    /// The same company as another shop.
    pub fn of(self, shop: Shop) -> Self {
        if shop == self.shop {
            return self;
        }
        let small = if self.customers < 2_000 { "-small" } else { "" };
        Self { company: format!("{}{small}", shop.name()), shop, ..self }
    }

    /// The events that add the products, in the order of their positions.
    pub fn products(&self) -> Vec<Body> {
        catalog::products(self.seed, self.products, self.shop.range()).into_iter().map(|(body, _)| body).collect()
    }
}
