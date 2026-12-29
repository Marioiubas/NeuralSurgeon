//! The event log in PostgreSQL.
//!
//! A command runs inside one transaction that locks its run: read what other workers added,
//! decide, append, commit. Two workers therefore never decide on the same old state.

use std::time::Duration;

use bizlab_log::{Body, Event, FormatError, Origin};
use postgres::{Client, Config, NoTls, Transaction};

use crate::command::Command;
use crate::engine::{Engine, Error, Session};
use crate::state::{Reply, State};

#[derive(Debug)]
pub enum StoreError {
    Database(postgres::Error),
    Format(FormatError),
    Engine(Error),
    UnknownRun(String),
}

impl std::fmt::Display for StoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Database(e) => match e.as_db_error() {
                Some(db) => write!(f, "database: {}", db.message()),
                None => write!(f, "database: {e}"),
            },
            Self::Format(e) => write!(f, "stored event: {e}"),
            Self::Engine(e) => write!(f, "{e}"),
            Self::UnknownRun(run) => write!(f, "unknown run {run}"),
        }
    }
}

impl std::error::Error for StoreError {}

impl From<postgres::Error> for StoreError {
    fn from(e: postgres::Error) -> Self {
        Self::Database(e)
    }
}
impl From<FormatError> for StoreError {
    fn from(e: FormatError) -> Self {
        Self::Format(e)
    }
}
impl From<Error> for StoreError {
    fn from(e: Error) -> Self {
        Self::Engine(e)
    }
}

/// Section 11: any event with a command key, except the ones that only accompany another.
fn is_main(event: &Event) -> bool {
    event.command_key.is_some()
        && !matches!(
            event.body,
            Body::LedgerPosted { .. }
                | Body::PaymentCaptured { .. }
                | Body::CreditTransferred { .. }
                | Body::OrderPlaced { origin: Origin::Exchange, .. }
        )
}

fn event_type(event: &Event) -> Result<String, FormatError> {
    Ok(serde_json::to_value(&event.body)?["type"].as_str().unwrap_or_default().to_owned())
}

fn insert(tx: &mut Transaction<'_>, run: &str, events: &[Event]) -> Result<(), StoreError> {
    let types = events.iter().map(event_type).collect::<Result<Vec<_>, _>>()?;
    let lines = events.iter().map(Event::to_line).collect::<Result<Vec<_>, _>>()?;
    let seqs: Vec<i64> = events.iter().map(|e| e.seq).collect();
    let ts: Vec<i64> = events.iter().map(|e| e.t).collect();
    let episodes: Vec<_> = events.iter().map(|e| e.episode.as_deref()).collect();
    let tickets: Vec<_> = events.iter().map(|e| e.ticket.as_deref()).collect();
    let keys: Vec<_> = events.iter().map(|e| e.command_key.as_deref()).collect();
    let mains: Vec<bool> = events.iter().map(is_main).collect();
    let prevs: Vec<&str> = events.iter().map(|e| e.prev_sha256.as_str()).collect();
    let shas: Vec<&str> = events.iter().map(|e| e.sha256.as_str()).collect();
    tx.execute(
        "insert into events (run, seq, t, type, episode, ticket, command_key, is_main, prev_sha256, sha256, line)
         select $1, * from unnest($2::bigint[], $3::bigint[], $4::text[], $5::text[], $6::text[], $7::text[],
                                  $8::boolean[], $9::text[], $10::text[], $11::text[])",
        &[&run, &seqs, &ts, &types, &episodes, &tickets, &keys, &mains, &prevs, &shas, &lines],
    )?;
    Ok(())
}

/// What the database does with a worker that it no longer hears. An open transaction holds the lock of the whole run, and
/// with the settings as they come a machine that has lost its network keeps it for two hours (`B6C_REGISTRATION.md`).
/// The last four concern connections over a network and do nothing on a local socket.
const LIMITS: &str = "set idle_in_transaction_session_timeout = '5s'; set tcp_keepalives_idle = 3;
    set tcp_keepalives_interval = 1; set tcp_keepalives_count = 3; set tcp_user_timeout = '6s'";
/// After so long without a sign of life from the database a worker gives up. A worker that waits for the lock hears it.
const SILENCE: Duration = Duration::from_secs(10);

pub struct Store {
    client: Client,
}

impl Store {
    pub fn connect(url: &str) -> Result<Self, StoreError> {
        let mut config: Config = url.parse()?;
        config
            .connect_timeout(SILENCE / 2)
            .tcp_user_timeout(SILENCE)
            .keepalives_idle(Duration::from_secs(3))
            .keepalives_interval(Duration::from_secs(1))
            .keepalives_retries(7);
        let mut client = config.connect(NoTls)?;
        client.batch_execute(LIMITS)?;
        Ok(Self { client })
    }

    /// Planted fault K5: the store as it was before.
    #[cfg(feature = "planted-bugs")]
    pub fn connect_without_limits(url: &str) -> Result<Self, StoreError> {
        Ok(Self { client: Client::connect(url, NoTls)? })
    }

    pub fn migrate(&mut self) -> Result<(), StoreError> {
        // Two starting workers must not create the tables at the same time.
        let mut tx = self.client.transaction()?;
        tx.execute("select pg_advisory_xact_lock(7306925)", &[])?;
        tx.batch_execute(include_str!("schema.sql"))?;
        Ok(tx.commit()?)
    }

    pub fn create_run(&mut self, run: &str, config: &str) -> Result<(), StoreError> {
        self.client.execute("insert into runs (run, config) values ($1, $2)", &[&run, &config])?;
        Ok(())
    }

    /// Stores a block of events that a single writer produced, in one transaction.
    pub fn append(&mut self, run: &str, events: &[Event]) -> Result<(), StoreError> {
        let mut tx = self.client.transaction()?;
        insert(&mut tx, run, events)?;
        Ok(tx.commit()?)
    }

    pub fn events(&mut self, run: &str, after: i64) -> Result<Vec<Event>, StoreError> {
        let rows =
            self.client.query("select line from events where run = $1 and seq > $2 order by seq", &[&run, &after])?;
        rows.iter().map(|r| Ok(Event::parse(r.get(0))?)).collect()
    }

    /// Rebuilds the state from the log alone.
    pub fn load(&mut self, run: &str) -> Result<State, StoreError> {
        let mut state = State::new();
        for event in self.events(run, 0)? {
            state.apply(&event).map_err(|f| StoreError::Engine(f.into()))?;
        }
        Ok(state)
    }

    /// The hash of one event, if the log is that long.
    pub fn sha256_at(&mut self, run: &str, seq: i64) -> Result<Option<String>, StoreError> {
        let row = self.client.query_opt("select line from events where run = $1 and seq = $2", &[&run, &seq])?;
        row.map(|r| Ok(Event::parse(r.get(0))?.sha256)).transpose()
    }

    /// Runs SQL as it is. Used by the checks to try to break the log.
    pub fn raw(&mut self, sql: &str) -> Result<(), StoreError> {
        Ok(self.client.batch_execute(sql)?)
    }
}

/// Where a test stops the process.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Crash {
    BeforeCommit,
    AfterCommit,
}

/// One worker on a stored run.
pub struct Worker {
    store: Store,
    run: String,
    engine: Option<Engine>,
}

impl Worker {
    pub fn open(store: Store, run: &str) -> Self {
        Self { store, run: run.to_owned(), engine: None }
    }

    /// Like [`Worker::open`], with an engine to start from: a planted defect, or a state already read.
    pub fn with(store: Store, run: &str, engine: Engine) -> Self {
        Self { store, run: run.to_owned(), engine: Some(engine) }
    }

    pub fn execute(&mut self, session: &Session, key: &str, command: &Command) -> Result<Reply, StoreError> {
        self.execute_or_crash(session, key, command, None)
    }

    pub fn execute_or_crash(
        &mut self,
        session: &Session,
        key: &str,
        command: &Command,
        crash: Option<Crash>,
    ) -> Result<Reply, StoreError> {
        self.transact(|engine| engine.execute(session, key, command), crash)
    }

    /// Decides in one transaction: what `action` sees is what every worker has stored until now, and
    /// nobody writes before its events are stored.
    pub fn transact<T>(
        &mut self,
        action: impl FnOnce(&mut Engine) -> Result<T, Error>,
        crash: Option<Crash>,
    ) -> Result<T, StoreError> {
        self.locked(|engine, _| Ok(action(engine)?), crash)
    }

    /// Like [`Worker::transact`], for an action that also reads or writes beside the log.
    pub fn locked<T>(
        &mut self,
        action: impl FnOnce(&mut Engine, &mut Transaction<'_>) -> Result<T, StoreError>,
        crash: Option<Crash>,
    ) -> Result<T, StoreError> {
        self.locked_until(action, |_| {}, crash)
    }

    /// Like [`Worker::locked`]; `last` runs when everything is written and only the commit is missing.
    pub fn locked_until<T>(
        &mut self,
        action: impl FnOnce(&mut Engine, &mut Transaction<'_>) -> Result<T, StoreError>,
        last: impl FnOnce(&T),
        crash: Option<Crash>,
    ) -> Result<T, StoreError> {
        // Taken out, and put back only after the commit: a state that is ahead of the
        // database is never used again.
        let mut engine = self.engine.take().unwrap_or_else(|| Engine::new(&self.run));
        let mut tx = self.store.client.transaction()?;
        if tx.query_opt("select 1 from runs where run = $1 for update", &[&self.run])?.is_none() {
            return Err(StoreError::UnknownRun(self.run.clone()));
        }
        let news = tx.query(
            "select line from events where run = $1 and seq > $2 order by seq",
            &[&self.run, &engine.state.seq],
        )?;
        for row in &news {
            engine.follow(&Event::parse(row.get(0))?).map_err(|f| StoreError::Engine(f.into()))?;
        }
        let answer = action(&mut engine, &mut tx)?;
        insert(&mut tx, &self.run, &engine.take_events())?;
        last(&answer);
        if crash == Some(Crash::BeforeCommit) {
            std::process::abort();
        }
        tx.commit()?;
        if crash == Some(Crash::AfterCommit) {
            std::process::abort();
        }
        self.engine = Some(engine);
        Ok(answer)
    }
}
