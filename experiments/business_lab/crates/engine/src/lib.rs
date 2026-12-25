//! The authoritative simulated company (`SPEC.md`).
//!
//! Agents propose commands. This crate checks them, and either appends events or records a
//! refusal. State is only ever the fold of the log.

pub mod bugs;
pub mod command;
pub mod engine;
pub mod notebook;
pub mod rng;
pub mod state;
pub mod store;

pub use bugs::{Bug, Bugs};
pub use command::Command;
pub use engine::{Engine, Error, Session};
pub use state::{Fault, Reply, State};
