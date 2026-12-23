//! Meridian Commerce: a fictional company that lives for a number of simulated days.
//!
//! No model is involved. Everything here follows from the seed.

pub mod baseline;
mod card;
mod catalog;
mod run;

use serde::{Deserialize, Serialize};

pub use card::Card;
pub use catalog::MANAGER;
pub use run::{Observer, Summary, assign, customer_decides, customer_says, run, start_episode};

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
        }
    }
}
