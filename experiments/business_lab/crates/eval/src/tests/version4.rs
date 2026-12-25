//! What version 4 of `SPEC.md` changes: a `stale-lease` refusal carries no key and no digest, so
//! that the key stays free for the worker that holds the ticket now.

use bizlab_log::{Body, Event, Reason};
use serde_json::json;

use super::log::*;
use super::violations::{refused, shirts};
use crate::Code;

/// A second worker has taken the ticket; the session is still that of the first.
fn taken_over() -> Log {
    let mut log = shirts();
    log.take_lease("T1", 2);
    log.lease = Some(1);
    log
}

fn returned() -> Body {
    return_opened("R1", "O1", 1, Reason::ChangedMind, 1000, None)
}

#[test]
fn the_new_worker_may_use_the_key_of_a_stale_command() {
    let mut log = taken_over();
    // As often as the old worker tries.
    log.add(SUP, refused("stale-lease"));
    log.add(SUP, refused("stale-lease"));
    log.lease = Some(2);
    log.cmd_key("k", SUP, [returned()]);
    // Also after the command of the new worker, for another command of the old one.
    log.lease = Some(1);
    log.add(SUP, refused("stale-lease"));
    log.assert_valid();
    // The key itself is still used only once.
    log.lease = Some(2);
    log.cmd_key("k", SUP, [Body::ToolRead { tool: "orders.list".into(), args: json!({}) }]);
    log.assert_one(Code::I7, None);
}

#[test]
fn a_stale_lease_refusal_has_neither_key_nor_digest() {
    let changes: [fn(&mut Event); 3] = [
        |e| (e.command_key, e.command_sha256) = (Some("k".into()), Some("x".into())),
        |e| e.command_key = Some("k".into()),
        |e| e.command_sha256 = Some("x".into()),
    ];
    for change in changes {
        let mut log = taken_over();
        log.add(SUP, refused("stale-lease"));
        log.assert_valid();
        log.edit(change);
        log.assert_one(Code::I8, None);
    }
}

#[test]
fn a_key_on_a_stale_lease_refusal_is_a_used_key() {
    let mut log = taken_over();
    let stale = log.cmd_key("k", SUP, [refused("stale-lease")]);
    log.lease = Some(2);
    let first = log.cmd_key("k", SUP, [returned()]);
    // One block with two main events: the same key directly after the refusal.
    assert_eq!(log.codes(), [(stale, Code::I8), (first, Code::I7)]);
}

#[test]
fn every_other_refusal_needs_a_key() {
    for code in ["role", "ticket", "scope", "not-found", "repeated", "stale_lease", "STALE-LEASE", ""] {
        let mut log = taken_over();
        log.cmd(SUP, [refused(code)]);
        log.assert_valid();
        log.add(SUP, refused(code));
        log.assert_one(Code::I8, None);
    }
}

#[test]
fn a_keyless_event_with_an_old_lease_is_no_refusal() {
    let mut log = taken_over();
    let seq = log.add(SUP, returned());
    assert_eq!(log.codes(), [(seq, Code::I8), (seq, Code::I9)]);
}
