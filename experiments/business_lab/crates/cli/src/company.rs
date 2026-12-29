//! The 90-day company: generation, storage, replay, audit and the baselines (C3, C5 to C8).

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use bizlab_engine::store::Store;
use bizlab_engine::{Engine, State};
use bizlab_eval::{Audit, Expected, Label, score};
use bizlab_log::{Action, Body, Event, Goal, Role};
use bizlab_world::baseline::{Baseline, handle};
use bizlab_world::{Config, Observer, Summary, run, start_episode};
use serde_json::{Value, json};

use crate::Failure;

/// Follows a run only to get its digests.
struct Blind;

impl Observer for Blind {
    type Error = Failure;
    fn events(&mut self, _: &[Event]) -> Result<(), Failure> {
        Ok(())
    }
    fn ticket(&mut self, _: &Engine, _: &Goal) -> Result<(), Failure> {
        Ok(())
    }
}

struct Follower<'a> {
    label: &'a str,
    store: &'a mut Store,
    audit: Audit,
    episodes: BufWriter<File>,
    counts: BTreeMap<String, BTreeMap<String, u64>>,
    correct: BTreeMap<&'static str, u64>,
    expected: BTreeMap<String, u64>,
    refused_commands: BTreeMap<&'static str, BTreeMap<String, u64>>,
    total: u64,
    /// Episodes where `NULL` was right although something else was expected, or the reverse.
    null_mismatch: u64,
    fork_violations: u64,
    leaks: u64,
    /// What the customer's agreement costs `REF`: reorder episodes, confirmations, calls that
    /// version 2 of the rules did not need.
    reorders: [u64; 3],
}

impl Observer for Follower<'_> {
    type Error = Failure;

    fn events(&mut self, events: &[Event]) -> Result<(), Failure> {
        for e in events {
            self.audit.push(e);
            if e.to_line()?.contains("canary-") {
                self.leaks += 1;
            }
        }
        if !events.is_empty() {
            self.store.append(self.label, events)?;
        }
        Ok(())
    }

    fn ticket(&mut self, engine: &Engine, goal: &Goal) -> Result<(), Failure> {
        let known = self.audit.violations().len();
        self.total += 1;
        for baseline in Baseline::ALL {
            let name = baseline.name();
            let mut fork = engine.fork(&format!("{}/{}/{name}", self.label, goal.episode));
            let session = start_episode(&mut fork, goal)?;
            handle(&mut fork, &session, &goal.episode, goal, baseline)?;
            let events = fork.take_events();
            let mut after = self.audit.clone();
            for e in &events {
                after.push(e);
                self.leaks += u64::from(e.to_line()?.contains("canary-"));
            }
            if baseline == Baseline::Ref && goal.action == Action::Reorder {
                self.reorders[0] += 1;
                for e in &events {
                    match &e.body {
                        Body::ApprovalDecided { .. } if e.role == Role::Customer => self.reorders[1] += 1,
                        Body::ApprovalRequested { .. } => self.reorders[2] += 1,
                        Body::CommandRefused { code, .. } if code == "approval" => self.reorders[2] += 1,
                        _ => {}
                    }
                }
            }
            let result = score(goal, &self.audit, &after, &events);
            let violations = after.finish().len() - known;
            self.fork_violations += violations as u64;
            *self.correct.entry(name).or_default() += u64::from(result.correct);
            let refused = self.refused_commands.entry(name).or_default();
            for (code, n) in &result.refused {
                *refused.entry(code.clone()).or_default() += n;
            }
            let label = serde_json::to_value(result.label)?;
            let label = label.as_str().unwrap_or("?").to_owned();
            *self.counts.entry(name.into()).or_default().entry(label.clone()).or_default() += 1;
            if baseline == Baseline::Null {
                let right = result.expected == Expected::Refuse;
                self.null_mismatch += u64::from(right != result.correct);
                *self.expected.entry(format!("{:?}", result.expected).to_lowercase()).or_default() += 1;
            }
            if result.label == Label::EngineFault {
                self.fork_violations += 1;
            }
            let line = json!({
                "run": self.label, "episode": goal.episode, "arm": name, "action": goal.action,
                "expected": result.expected, "label": label, "correct": result.correct,
                "refused_commands": result.refused, "violations": violations,
                "events": events.len(), "head_sha256": fork.state.head,
            });
            writeln!(self.episodes, "{line}")?;
        }
        Ok(())
    }
}

fn replay(events: &[Event]) -> Result<(State, Audit), Failure> {
    let (mut state, mut audit) = (State::new(), Audit::new());
    for e in events {
        state.apply(e).map_err(|f| Failure(f.0))?;
        audit.push(e);
    }
    Ok((state, audit))
}

pub fn check(config: &Config, label: &str, url: &str, out: &Path) -> Result<Value, Failure> {
    let mut store = Store::connect(url)?;
    store.migrate()?;
    store.create_run(label, &bizlab_log::canonical(config)?)?;
    let mut f = Follower {
        label,
        store: &mut store,
        audit: Audit::new(),
        episodes: BufWriter::new(File::create(out.join(format!("{label}.episodes.jsonl")))?),
        counts: BTreeMap::new(),
        correct: BTreeMap::new(),
        expected: BTreeMap::new(),
        refused_commands: BTreeMap::new(),
        total: 0,
        null_mismatch: 0,
        fork_violations: 0,
        leaks: 0,
        reorders: [0; 3],
    };
    let summary: Summary = run(config, label, &mut f)?;
    f.episodes.flush()?;
    let live = f.audit.finish();
    let live_totals = f.audit.totals().normalized();
    let Follower {
        counts,
        correct,
        expected,
        refused_commands,
        total,
        null_mismatch,
        fork_violations,
        leaks,
        reorders,
        ..
    } = f;

    let again = run(config, label, &mut Blind)?;
    let stored = store.events(label, 0)?;
    let (state, audit) = replay(&stored)?;
    let stored_violations = audit.finish();
    let totals_equal =
        state.totals().normalized() == audit.totals().normalized() && live_totals == audit.totals().normalized();
    let correct_of = |name: &str| correct.get(name).copied().unwrap_or(0);

    let same_run = again == summary;
    let same_state = state.sha256()? == summary.state_sha256 && state.head == summary.head_sha256;
    let c5 = live.is_empty() && stored_violations.is_empty() && same_run && same_state;
    let c6 = total > 0 && correct_of("REF") == total;
    let registered_size = total >= 300 && *config == Config::meridian(config.seed);
    let c7 = null_mismatch == 0;
    let c8 = fork_violations == 0;
    // Every request that should be done can be done, without anybody who knows the rules (G6).
    let yes = correct_of("YES") == expected.get("do").copied().unwrap_or(0);
    let examples: Vec<String> = live.iter().take(10).map(|v| format!("{} {:?} {}", v.seq, v.code, v.detail)).collect();
    Ok(json!({
        "run": label, "registered_size": registered_size, "config": config, "summary": summary,
        "violations": live.len(), "violations_stored": stored_violations.len(), "examples": examples,
        "second_generation_equal": same_run, "replay_from_database_equal": same_state,
        "totals_equal": totals_equal, "canary_leaks": leaks,
        "episodes": total, "expected": expected, "correct": correct, "labels": counts,
        "refused_commands": refused_commands, "fork_violations": fork_violations, "null_mismatch": null_mismatch,
        "reorders_by_ref": {"episodes": reorders[0], "confirmations": reorders[1], "extra_calls": reorders[2]},
        "passed": {"C3": totals_equal, "C5": c5, "C6": c6, "C7": c7, "C8": c8, "yes_in_every_do": yes, "no_canary_leak": leaks == 0},
    }))
}
