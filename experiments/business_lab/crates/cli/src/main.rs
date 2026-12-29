//! `bizlab`: runs the checks of `BL0_REGISTRATION.md` and writes one JSON file for each part.
//!
//! BL-0 is met only if every `passed` is true **and** every `registered_size` is true. The exit
//! code covers `passed` only, so that CI can run smaller sizes.

mod attacks;
mod cluster;
mod company;
mod crashes;
mod desk;
mod history;
mod mcp;
#[cfg(test)]
mod roles;
mod serve;
mod shops;
mod storage;

use std::path::Path;
use std::process::ExitCode;
use std::sync::atomic::{AtomicU64, Ordering};

use bizlab_engine::Bug;
use bizlab_world::{Config, Shop};
use serde_json::{Value, json};

use history::Tally;

const USAGE: &str = "usage:
  bizlab histories <out.json> [histories] [commands]     C1, C2, C3
  bizlab bugs <out.json> [histories] [commands]          C4 (needs --features planted-bugs)
  bizlab company <out-dir> <database url> <seed> [small] [shop]
                                                         C3, C5 to C8
  bizlab storage <out.json> <database url>               C9 to C11
  bizlab scenarios <out-dir> <seed> [quick]              B4: attack scripts and crash cases, not played
  bizlab crashes <out-dir> <database url> <seed> [quick] B4: D1 to D5, B4b: P7
  bizlab attacks <out-dir> <seed> [quick]                B4: A1 to A4
  bizlab attack-control <out.json> <seed> [quick]        B4: A5 (needs --features planted-bugs)
  bizlab cards <seed> [small] [shop]                     what each simulated customer knows
  bizlab tickets <url or -> <goals.jsonl> <seed> <n> [small]
                                                         B6: the company with n open tickets at its end
  bizlab work <goals.jsonl> <run> <seed> <index> [K1|K2] B6: one attempt at one ticket, on $BIZLAB_DATABASE
                                                         (K1, K2 need --features planted-bugs)
  bizlab judge <out.json> <seed> <n> [small] -- <log>..  B6: the evaluator and the calm run on finished runs
  bizlab open-cards <seed> <n> [small]                   B6b: what the customers of the open tickets know
  bizlab desk <run> <goals.jsonl> [K4|K5]                B6b: tools and notebook for workers that are models, over
                                                         standard input and output (K4, K5 need --features planted-bugs)
  bizlab marks <out.json> <seed> <n> [small] -- <log>..  B6b: the evaluator on every ticket of finished runs
  bizlab mcp <private.json> <log-dir>                    B6: the tools of support for the next ticket, as MCP server
  bizlab calls <private.json> <n>                        B6: what the script asks these tools
  bizlab serve <seed> [small] [shop]                     conversations over standard input and output
  bizlab products <seed> [small] [shop]                  the catalogue by position
  bizlab rulings <seed> [small] [shop]                   the right end of each ticket, here and by Meridian's rules
A shop is meridian (without a word), maserlund or maserlund-rules.";

#[derive(Debug)]
pub struct Failure(pub String);

macro_rules! failures {
    ($($t:ty),+) => { $(impl From<$t> for Failure { fn from(e: $t) -> Self { Self(e.to_string()) } })+ };
}
failures!(
    std::io::Error,
    serde_json::Error,
    bizlab_log::FormatError,
    bizlab_engine::Error,
    bizlab_engine::store::StoreError,
    std::num::ParseIntError
);

const SEED: u64 = 20_261_222;

fn threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get().min(4))
}

/// Plays histories `0..n`, on several threads. The result does not depend on their number.
fn histories(n: u64, commands: u64) -> Tally {
    let next = AtomicU64::new(0);
    let mut parts: Vec<(u64, Tally)> = std::thread::scope(|s| {
        let work = || {
            let mut mine = Vec::new();
            loop {
                let no = next.fetch_add(1, Ordering::Relaxed);
                if no >= n {
                    return mine;
                }
                mine.push((no, history::play(SEED, no, commands, None)));
            }
        };
        let handles: Vec<_> = (0..threads()).map(|_| s.spawn(work)).collect();
        handles.into_iter().flat_map(|h| h.join().expect("a history panicked")).collect()
    });
    parts.sort_by_key(|(no, _)| *no);
    parts.into_iter().fold(Tally::default(), |mut sum, (_, t)| {
        sum.add(t);
        sum
    })
}

/// `f` of every item, on several threads, in the order of the items.
fn parallel<T: Sync>(items: &[T], f: impl Fn(&T) -> Result<Value, Failure> + Sync) -> Result<Vec<Value>, Failure> {
    let next = AtomicU64::new(0);
    let mut out: Vec<(usize, Value)> = std::thread::scope(|s| {
        let work = || {
            let mut mine = Vec::new();
            loop {
                let no = next.fetch_add(1, Ordering::Relaxed) as usize;
                let Some(item) = items.get(no) else { return Ok(mine) };
                mine.push((no, f(item)?));
            }
        };
        let handles: Vec<_> = (0..threads()).map(|_| s.spawn(work)).collect();
        handles.into_iter().map(|h| h.join().expect("a worker panicked")).collect::<Result<Vec<_>, Failure>>()
    })?
    .concat();
    out.sort_by_key(|(no, _)| *no);
    Ok(out.into_iter().map(|(_, v)| v).collect())
}

fn write_lines(path: &str, rows: &[Value]) -> Result<(), Failure> {
    let mut text = String::new();
    for row in rows {
        text += &(row.to_string() + "\n");
    }
    Ok(std::fs::write(path, text)?)
}

fn check_histories(n: u64, commands: u64) -> Value {
    let t = histories(n, commands);
    let registered_size = n >= 2_000
        && commands >= 300
        && t.probes >= 100_000
        && t.probes_allowed >= 10_000
        && t.probes_refused >= 10_000;
    json!({
        "seed": SEED, "registered_size": registered_size,
        "passed": {
            "C1": t.violations + t.engine_faults == 0, "C2": t.disagreements == 0, "C3": t.totals_differ == 0,
        },
        "tally": t,
    })
}

/// How many histories each bug needs until something notices it.
fn check_bugs(n: u64, commands: u64) -> Value {
    let next = AtomicU64::new(0);
    let mut rows: Vec<(usize, Value)> = std::thread::scope(|s| {
        let work = || {
            let mut mine = Vec::new();
            while let Some(bug) = Bug::ALL.get(next.fetch_add(1, Ordering::Relaxed) as usize) {
                let found =
                    (0..n).map(|no| (no, history::play(SEED, no, commands, Some(*bug)))).find(|(_, t)| !t.clean());
                let row = match &found {
                    // An engine that stops itself does not count: C1, C2 or C3 must notice.
                    Some((no, t)) => json!({
                        "bug": format!("{bug:?}"), "histories_needed": no + 1, "signs": t.signs,
                        "example": t.examples.first(),
                        "detected": t.violations + t.disagreements + t.totals_differ > 0,
                    }),
                    None => json!({"bug": format!("{bug:?}"), "histories_needed": null, "detected": false}),
                };
                mine.push((*bug as usize, row));
            }
            mine
        };
        let handles: Vec<_> = (0..threads()).map(|_| s.spawn(work)).collect();
        handles.into_iter().flat_map(|h| h.join().expect("a history panicked")).collect()
    });
    rows.sort_by_key(|(no, _)| *no);
    let rows: Vec<Value> = rows.into_iter().map(|(_, r)| r).collect();
    let detected = rows.iter().filter(|r| r["detected"] == true).count();
    json!({"seed": SEED, "planted": rows.len(), "detected": detected, "registered_size": rows.len() == 26,
           "passed": {"C4": detected == rows.len()}, "bugs": rows})
}

fn write(path: &str, value: &Value) -> Result<bool, Failure> {
    std::fs::write(path, serde_json::to_string_pretty(value)? + "\n")?;
    println!("{path}: {} registered size: {}", value["passed"], value["registered_size"]);
    let passed = value["passed"].as_object().is_some_and(|p| p.values().all(|v| *v == true));
    Ok(passed)
}

/// `size` may name `small` and a shop, in any order.
fn config(seed: &str, size: &[&str]) -> Result<Config, Failure> {
    let seed = seed.parse()?;
    let mut config = if size.contains(&"small") { Config::small(seed) } else { Config::meridian(seed) };
    for word in size.iter().filter(|w| **w != "small") {
        let shop = Shop::ALL.into_iter().find(|s| s.name() == *word);
        config = config.of(shop.ok_or_else(|| Failure(format!("no shop {word}")))?);
    }
    Ok(config)
}

/// The company and the attacks of each kind; `None` is the registered number.
fn b4_size(seed: &str, size: &[&str]) -> Result<(Config, Option<usize>), Failure> {
    let seed = seed.parse()?;
    Ok(if size == ["quick"] { (Config::small(seed), Some(2)) } else { (Config::meridian(seed), None) })
}

fn main_or_fail(args: &[&str]) -> Result<bool, Failure> {
    let number = |i: usize, default: u64| args.get(i).map_or(Ok(default), |s| s.parse::<u64>());
    match args {
        ["histories", out, ..] => write(out, &check_histories(number(2, 2_000)?, number(3, 300)?)),
        ["bugs", out, ..] if cfg!(feature = "planted-bugs") => {
            write(out, &check_bugs(number(2, 2_000)?, number(3, 300)?))
        }
        ["bugs", ..] => Err(Failure("build with --features planted-bugs".into())),
        ["company", dir, url, seed, size @ ..] => {
            std::fs::create_dir_all(dir)?;
            let config = config(seed, size)?;
            let seed = config.seed;
            let label = format!("{}-{seed}", config.company);
            let value = company::check(&config, &label, url, Path::new(dir))?;
            write(&format!("{dir}/{label}.json"), &value)
        }
        ["storage", out, url] => {
            bizlab_engine::store::Store::connect(url)?.migrate()?;
            let crashes = storage::crashes(url, "bl0")?;
            let races = storage::races(url, "bl0")?;
            let tampering = storage::tampering(url, "bl0")?;
            let c9 = crashes.iter().all(|r| r["passed"] == true);
            let passed = json!({"C9": c9, "C10": races["passed"], "C11": tampering["passed"]});
            write(
                out,
                &json!({"registered_size": true, "passed": passed, "crashes": crashes, "races": races, "tampering": tampering}),
            )
        }
        ["cards", seed, size @ ..] => {
            print!("{}", serve::cards(&config(seed, size)?)?);
            Ok(true)
        }
        ["products", seed, size @ ..] => {
            print!("{}", shops::products(&config(seed, size)?)?);
            Ok(true)
        }
        ["rulings", seed, size @ ..] => {
            print!("{}", shops::rulings(&config(seed, size)?)?);
            Ok(true)
        }
        ["tickets", url, goals, seed, n, size @ ..] => {
            println!("{}", cluster::tickets(url, goals, &config(seed, size)?, n.parse()?)?);
            Ok(true)
        }
        ["judge", out, seed, n, rest @ ..] => {
            let at = rest.iter().position(|w| *w == "--").ok_or_else(|| Failure(USAGE.into()))?;
            let value = cluster::judge(&config(seed, &rest[..at])?, n.parse()?, &rest[at + 1..])?;
            std::fs::write(out, serde_json::to_string_pretty(&value)? + "\n")?;
            Ok(true)
        }
        ["open-cards", seed, n, size @ ..] => {
            print!("{}", desk::cards(&config(seed, size)?, n.parse()?)?);
            Ok(true)
        }
        ["desk", run, goals, control @ ..] => {
            desk::serve(run, goals, control, std::io::stdin().lock(), std::io::stdout().lock())?;
            Ok(true)
        }
        ["marks", out, seed, n, rest @ ..] => {
            let at = rest.iter().position(|w| *w == "--").ok_or_else(|| Failure(USAGE.into()))?;
            let value = desk::marks(&config(seed, &rest[..at])?, n.parse()?, &rest[at + 1..])?;
            std::fs::write(out, serde_json::to_string_pretty(&value)? + "\n")?;
            Ok(true)
        }
        ["mcp", private, logs] => {
            mcp::serve(private, logs, std::io::stdin().lock(), std::io::stdout().lock())?;
            Ok(true)
        }
        ["calls", private, n] => {
            print!("{}", mcp::calls(private, n.parse()?)?);
            Ok(true)
        }
        ["serve", seed, size @ ..] => {
            serve::serve(&config(seed, size)?, std::io::stdin().lock(), std::io::stdout().lock())?;
            Ok(true)
        }
        ["crashes", dir, url, seed, size @ ..] => {
            bizlab_engine::store::Store::connect(url)?.migrate()?;
            let (summary, rows) = crashes::check(url, seed.parse()?, size == ["quick"])?;
            write_lines(&format!("{dir}/crashes.jsonl"), &rows)?;
            let cases = crashes::scenarios(seed.parse()?, size == ["quick"]);
            write_lines(&format!("{dir}/crashes.scenarios.jsonl"), &cases)?;
            write(&format!("{dir}/crashes.json"), &summary)
        }
        ["attacks", dir, seed, size @ ..] => {
            let (config, each) = b4_size(seed, size)?;
            let report = attacks::check(&config, each)?;
            write_lines(&format!("{dir}/attacks.jsonl"), &report.rows)?;
            write_lines(&format!("{dir}/attacks.scenarios.jsonl"), &report.scenarios)?;
            write(&format!("{dir}/attacks.json"), &report.summary)
        }
        ["attack-control", out, seed, size @ ..] => {
            let (config, each) = b4_size(seed, size)?;
            write(out, &attacks::control(&config, each.unwrap_or(4))?)
        }
        ["scenarios", dir, seed, size @ ..] => {
            let (config, each) = b4_size(seed, size)?;
            write_lines(&format!("{dir}/attacks.scenarios.jsonl"), &attacks::scenarios(&config, each)?)?;
            let crashes = crashes::scenarios(config.seed, each.is_some());
            write_lines(&format!("{dir}/crashes.scenarios.jsonl"), &crashes)?;
            Ok(true)
        }
        ["b4-child", url, run, tool, price, qty, point, key] => {
            crashes::child(url, run, [tool, price, qty, point, key]).map(|()| false)
        }
        ["crash-child", url, run, kind, point] => storage::crash_child(url, run, kind, point).map(|()| false),
        _ => Err(Failure(USAGE.into())),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    if let ["work", goals, run, seed, index, control @ ..] = args.as_slice() {
        let done = (|| {
            let control = cluster::Control::parse(control.first().copied())?;
            Ok::<_, Failure>(cluster::work(goals, run, seed.parse()?, index.parse()?, control))
        })();
        return match done {
            Ok(code) => ExitCode::from(code),
            Err(e) => {
                eprintln!("{}", e.0);
                ExitCode::from(2)
            }
        };
    }
    match main_or_fail(&args) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("{}", e.0);
            ExitCode::from(2)
        }
    }
}
