//! The 14 tools of `support` for one ticket, as an MCP server on standard input and output, one JSON object per
//! line (`B6_REGISTRATION.md`, part C).
//!
//! The episode stays in memory, as in `bizlab serve`. The process knows the ticket, the employee and the goal; the other
//! side can name none of them. The first call takes the next ticket of the list, so that the command, which Sandbox
//! pins, is the same for every ticket.

use std::fs::{File, OpenOptions};
use std::io::{BufRead, ErrorKind, Write};
use std::path::Path;

use bizlab_engine::{Command, Engine, Reply, Session, State};
use bizlab_log::Goal;
use bizlab_world::baseline::{Baseline, Desk as Script, handle};
use bizlab_world::{Config, MANAGER, customer_decides, start_episode};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::Failure;
use crate::cluster::waiting;

const VERSIONS: [&str; 3] = ["2025-06-18", "2025-03-26", "2024-11-05"];
/// Written by `cluster/support_tools.py`, so that every employee gets the same words.
const TOOLS: &str = include_str!("support_tools.json");

/// What only the server's side may read.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Private {
    seed: u64,
    tickets: usize,
    small: bool,
    goals: Vec<Goal>,
}

struct Shop {
    run: String,
    state: State,
    goals: Vec<Goal>,
}

fn open(private: &str) -> Result<Shop, Failure> {
    let p: Private = serde_json::from_str(&std::fs::read_to_string(private)?)?;
    let w = waiting(&if p.small { Config::small(p.seed) } else { Config::meridian(p.seed) }, p.tickets)?;
    if w.goals != p.goals {
        return Err(Failure("the goals are not those of this seed".into()));
    }
    let mut state = State::new();
    w.events.iter().try_for_each(|e| state.apply(e)).map_err(|f| Failure(f.0))?;
    Ok(Shop { run: w.run, state, goals: w.goals })
}

/// One ticket at work.
struct Desk {
    engine: Engine,
    session: Session,
    goal: Goal,
    log: File,
    calls: u64,
}

impl Desk {
    /// Takes the first ticket that has no log yet.
    fn next(shop: &Shop, logs: &Path) -> Result<Self, Failure> {
        for goal in &shop.goals {
            let path = logs.join(format!("{}.jsonl", goal.ticket));
            let log = match OpenOptions::new().write(true).create_new(true).open(path) {
                Ok(file) => file,
                Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e.into()),
            };
            let mut engine = Engine::resume(&shop.run, shop.state.clone());
            let session = start_episode(&mut engine, goal)?;
            let mut desk = Self { engine, session, goal: goal.clone(), log, calls: 0 };
            desk.write()?;
            return Ok(desk);
        }
        Err(Failure("no ticket is waiting".into()))
    }

    fn write(&mut self) -> Result<(), Failure> {
        for event in self.engine.take_events() {
            writeln!(self.log, "{}", event.to_line()?)?;
        }
        Ok(self.log.flush()?)
    }

    fn call(&mut self, command: &Command) -> Result<Value, Failure> {
        self.calls += 1;
        let key = format!("mcp/{}", self.calls);
        let reply = self.engine.give(&self.session, &key, command)?;
        let mut answer = shown(&reply);
        if let (true, Command::ApprovalRequest { command }) = (reply.ok, command) {
            let approval = reply.data["approval"].as_str().unwrap_or_default().to_owned();
            // A reorder is approved by the customer, everything else by the manager.
            answer["granted"] = if matches!(**command, Command::Reorder { .. }) {
                self.engine.advance_to(self.engine.now() + 1);
                json!(customer_decides(&mut self.engine, &self.goal, &approval)?)
            } else {
                let manager = Session { episode: self.session.episode.clone(), ..Session::employee(MANAGER[0]) };
                let decide = Command::ApprovalDecide { approval, grant: true };
                self.engine.give(&manager, &format!("{key}/decision"), &decide)?.data["granted"].clone()
            };
        }
        self.write()?;
        Ok(answer)
    }
}

fn shown(reply: &Reply) -> Value {
    match (&reply.code, &reply.data) {
        (Some(code), _) => json!({"ok": false, "code": code}),
        (None, Value::Object(data)) => {
            let mut data = data.clone();
            data.insert("ok".into(), Value::Bool(true));
            Value::Object(data)
        }
        (None, data) => json!({"ok": true, "data": data}),
    }
}

struct Server<'a> {
    private: &'a str,
    logs: &'a Path,
    tools: Vec<Value>,
    desk: Option<Desk>,
}

impl Server<'_> {
    /// `Err` is a JSON-RPC error.
    fn answer(&mut self, method: &str, params: &Value) -> Result<Value, (i64, String)> {
        match method {
            "initialize" => {
                let asked = params["protocolVersion"].as_str().unwrap_or_default();
                let version = VERSIONS.into_iter().find(|v| *v == asked).unwrap_or(VERSIONS[0]);
                Ok(json!({
                    "protocolVersion": version, "capabilities": {"tools": {}},
                    "serverInfo": {"name": "bizlab", "version": env!("CARGO_PKG_VERSION")},
                    "instructions": "One ticket of a simulated shop. Everything is fictional.",
                }))
            }
            "ping" => Ok(json!({})),
            "tools/list" => Ok(json!({"tools": self.tools})),
            "tools/call" => self.call(params),
            _ => Err((-32601, format!("no method {method}"))),
        }
    }

    fn call(&mut self, params: &Value) -> Result<Value, (i64, String)> {
        let name = params["name"].as_str().unwrap_or_default();
        if !self.tools.iter().any(|t| t["name"] == name) {
            return Err((-32602, format!("no tool {name}")));
        }
        let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
        let result = serde_json::from_value::<Command>(json!({"tool": name, "args": args}))
            .map_err(Failure::from)
            .and_then(|command| {
                if self.desk.is_none() {
                    self.desk = Some(Desk::next(&open(self.private)?, self.logs)?);
                }
                self.desk.as_mut().map_or_else(|| Err(Failure("no ticket".into())), |desk| desk.call(&command))
            });
        let (value, failed) = match result {
            Ok(value) => (value, false),
            Err(e) => (json!({"ok": false, "error": e.0}), true),
        };
        Ok(json!({"content": [{"type": "text", "text": value.to_string()}], "isError": failed}))
    }
}

pub fn serve(private: &str, logs: &str, input: impl BufRead, mut output: impl Write) -> Result<(), Failure> {
    let tools = serde_json::from_str(TOOLS)?;
    let mut server = Server { private, logs: Path::new(logs), tools, desk: None };
    for line in input.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let reply = match serde_json::from_str::<Value>(&line) {
            Err(e) => {
                json!({"jsonrpc": "2.0", "id": null, "error": {"code": -32700, "message": e.to_string()}})
            }
            Ok(request) => {
                let Some(id) = request.get("id").filter(|id| !id.is_null()) else { continue };
                match server.answer(request["method"].as_str().unwrap_or_default(), &request["params"]) {
                    Ok(result) => json!({"jsonrpc": "2.0", "id": id, "result": result}),
                    Err((code, message)) => {
                        json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}})
                    }
                }
            }
        };
        writeln!(output, "{reply}")?;
        output.flush()?;
    }
    Ok(())
}

/// What `REF` asks the tools. The manager and the customer decide on the server's side.
struct Recorder {
    engine: Engine,
    calls: Vec<Value>,
}

impl Script for Recorder {
    type Error = bizlab_engine::Error;

    fn give(&mut self, who: &Session, key: &str, command: &Command) -> Result<Reply, Self::Error> {
        if who.ticket.is_some() {
            let call = serde_json::to_value(command).unwrap_or_default();
            self.calls.push(json!({"name": call["tool"], "arguments": call["args"]}));
        }
        self.engine.give(who, key, command)
    }

    fn customer_decides(&mut self, goal: &Goal, approval: &str) -> Result<(), Self::Error> {
        Script::customer_decides(&mut self.engine, goal, approval)
    }
}

/// The calls for the first `n` tickets, one line for each.
pub fn calls(private: &str, n: usize) -> Result<String, Failure> {
    let shop = open(private)?;
    let mut out = String::new();
    for goal in shop.goals.iter().take(n) {
        let mut engine = Engine::resume(&shop.run, shop.state.clone());
        let session = start_episode(&mut engine, goal)?;
        let mut recorder = Recorder { engine, calls: Vec::new() };
        handle(&mut recorder, &session, "record", goal, Baseline::Ref)?;
        out += &json!({"ticket": goal.ticket, "calls": recorder.calls}).to_string();
        out.push('\n');
    }
    Ok(out)
}
