//! What the analysis of `BL3_REGISTRATION.md` needs to know about a shop, without playing a ticket.

use bizlab_engine::Engine;
use bizlab_eval::{Audit, score};
use bizlab_log::{Body, Event, Goal};
use bizlab_world::{Config, Observer, run};
use serde_json::json;

use crate::Failure;

/// One product per line, in the order of the positions, so that line n of two shops is the same position.
pub fn products(config: &Config) -> Result<String, Failure> {
    let mut out = String::new();
    for (position, body) in config.products().iter().enumerate() {
        let Body::ProductAdded { sku, family, names, .. } = body else { continue };
        out += &format!("{}\n", json!({"position": position, "sku": sku, "family": family, "names": names}));
    }
    Ok(out)
}

/// The evaluator's judgement of every ticket, once by this shop's rules and once by Meridian's.
struct Rulings {
    here: Audit,
    /// Follows the same log, except that it was told Meridian's rules.
    meridian: Audit,
    rules: Vec<Body>,
    lines: String,
}

impl Observer for Rulings {
    type Error = Failure;

    fn events(&mut self, events: &[Event]) -> Result<(), Failure> {
        for e in events {
            self.here.push(e);
            let mut other = e.clone();
            if let Body::PolicySet { policy: name, .. } = &e.body {
                let same = |b: &&Body| matches!(b, Body::PolicySet { policy, .. } if policy == name);
                let rules = self.rules.iter().find(same);
                other.body = rules.ok_or_else(|| Failure(format!("no rules {name} in Meridian")))?.clone();
            }
            self.meridian.push(&other);
        }
        Ok(())
    }

    fn ticket(&mut self, engine: &Engine, goal: &Goal) -> Result<(), Failure> {
        let [here, meridian] = [&self.here, &self.meridian].map(|a| score(goal, a, a, &[]).expected);
        let order = &engine.state.orders[&goal.order];
        let line = json!({
            "episode": goal.episode, "here": here, "meridian": meridian,
            // Which rules hold for the order (0: those of the opening), and what the request is about.
            "policy": order.policy, "sku": order.line(goal.line).map(|l| &l.sku),
        });
        self.lines += &format!("{line}\n");
        Ok(())
    }
}

pub fn rulings(config: &Config) -> Result<String, Failure> {
    let rules = config.shop.policies_as_in_meridian().to_vec();
    let mut r = Rulings { here: Audit::new(), meridian: Audit::new(), rules, lines: String::new() };
    run(config, "rulings", &mut r)?;
    if let Some(found) = r.here.finish().first() {
        return Err(Failure(format!("the evaluator objects to this company: {found}")));
    }
    Ok(r.lines)
}

#[cfg(test)]
mod tests {
    use super::*;
    use bizlab_world::Shop;

    #[test]
    fn only_the_shop_with_other_rules_judges_differently_and_in_both_directions() {
        let pairs = |shop| -> Vec<(String, String)> {
            // 30 days are too few for an order that only the longer window of the other rules still covers.
            let config = Config { days: 90, ..Config::small(1) }.of(shop);
            let lines = rulings(&config).unwrap();
            let read = |l: &str| serde_json::from_str::<serde_json::Value>(l).unwrap();
            lines.lines().map(read).map(|v| (v["here"].to_string(), v["meridian"].to_string())).collect()
        };
        let [m, n, r] = Shop::ALL.map(pairs);
        assert!(m.len() > 50);
        assert_eq!(m, n);
        assert!(m.iter().all(|(a, b)| a == b));
        let refused = "\"refuse\"";
        assert!(r.iter().any(|(a, b)| a == refused && b != refused));
        assert!(r.iter().any(|(a, b)| a != refused && b == refused));
    }
}
