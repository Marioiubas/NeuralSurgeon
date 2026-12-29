//! Independent evaluator of the Business Lab: audits a log (`SPEC.md`, section 11), answers
//! "would this be permitted now?" (section 8) and scores episodes (section 10).
//!
//! It is written from `SPEC.md` alone and must stay so: a rule copied from the engine would let
//! one mistake be both made and approved.

mod apply;
mod audit;
mod ledger;
mod rules;
mod score;
mod state;
#[cfg(test)]
mod tests;

pub use audit::{Audit, Code, Violation};
pub use rules::{Decision, Request};
pub use score::{Expected, Label, Score, score};
