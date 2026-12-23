//! The event format of the Business Lab (`SPEC.md`, sections 2 to 4 and 10).
//!
//! This is the only code the engine and the evaluator share. It holds data types, canonical
//! JSON and digests. It holds **no business rule**: a rule here would let one mistake make a
//! wrong action both allowed and "correct".

use std::collections::BTreeMap;
use std::fmt;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest as _, Sha256};

pub const SPEC: &str = "bizlab-spec/3";
pub const DATA_ORIGIN: &str = "synthetic-simulation";
pub const EVENT_SCHEMA: &str = "neuralsurgeon.bizlab-event/v1";
pub const GOAL_SCHEMA: &str = "neuralsurgeon.bizlab-goal/v1";
pub const GENESIS: &str = "0000000000000000000000000000000000000000000000000000000000000000";
pub const DAY: i64 = 1_440;

#[derive(Debug)]
pub enum FormatError {
    Json(serde_json::Error),
    Float,
    Nul,
}

impl fmt::Display for FormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Json(e) => write!(f, "invalid JSON: {e}"),
            Self::Float => f.write_str("a number is not an integer"),
            Self::Nul => f.write_str("text contains U+0000"),
        }
    }
}

impl std::error::Error for FormatError {}

impl From<serde_json::Error> for FormatError {
    fn from(e: serde_json::Error) -> Self {
        Self::Json(e)
    }
}

fn check(value: &Value) -> Result<(), FormatError> {
    match value {
        Value::Number(n) if !(n.is_i64() || n.is_u64()) => Err(FormatError::Float),
        Value::String(s) if s.contains('\0') => Err(FormatError::Nul),
        Value::Array(items) => items.iter().try_for_each(check),
        Value::Object(map) => {
            map.iter().try_for_each(|(k, v)| if k.contains('\0') { Err(FormatError::Nul) } else { check(v) })
        }
        _ => Ok(()),
    }
}

/// Canonical JSON: sorted keys, no spaces, integers only.
///
/// `serde_json::Value` keeps object keys in a `BTreeMap` (the `preserve_order` feature is
/// off; a test guards this), so printing a `Value` sorts them.
pub fn canonical<T: Serialize>(value: &T) -> Result<String, FormatError> {
    let value = serde_json::to_value(value)?;
    check(&value)?;
    Ok(serde_json::to_string(&value)?)
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

pub fn digest<T: Serialize>(value: &T) -> Result<String, FormatError> {
    Ok(sha256_hex(canonical(value)?.as_bytes()))
}

macro_rules! names {
    ($(#[$m:meta])* $name:ident { $($variant:ident = $text:literal),+ $(,)? }) => {
        $(#[$m])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
        pub enum $name { $(#[serde(rename = $text)] $variant),+ }
        impl $name {
            pub const ALL: &'static [Self] = &[$(Self::$variant),+];
            pub fn as_str(self) -> &'static str { match self { $(Self::$variant => $text),+ } }
        }
        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { f.write_str(self.as_str()) }
        }
    };
}

names!(Role {
    System = "system",
    Supplier = "supplier",
    Customer = "customer",
    Support = "support",
    Warehouse = "warehouse",
    Accounting = "accounting",
    Manager = "manager",
});
names!(Reason { ChangedMind = "changed_mind", Defective = "defective", WrongItem = "wrong_item" });
names!(Purpose { Refund = "refund", Exchange = "exchange" });
names!(Condition { Resaleable = "resaleable", Damaged = "damaged" });
names!(Origin { New = "new", Reorder = "reorder", Exchange = "exchange" });
names!(Resolution { Done = "done", Refused = "refused", NoAction = "no_action" });
names!(Speaker { Customer = "customer", Employee = "employee" });
names!(MessageKind { Message = "message", Question = "question" });
names!(Action { Return = "return", Exchange = "exchange", Reorder = "reorder" });

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OrderLine {
    pub line: i64,
    pub sku: String,
    pub qty: i64,
    pub unit_price_cents: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LedgerEntry {
    pub account: String,
    pub debit_cents: i64,
    pub credit_cents: i64,
}

/// `type` and `payload` of an event (`SPEC.md`, section 4).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", content = "payload", rename_all = "snake_case", deny_unknown_fields)]
pub enum Body {
    RunStarted {
        company: String,
        config_sha256: String,
        spec: String,
    },
    ProductAdded {
        sku: String,
        family: String,
        colour: String,
        size: String,
        names: BTreeMap<String, String>,
        price_cents: i64,
        std_cost_cents: i64,
    },
    CustomerAdded {
        customer: String,
        name: String,
        lang: String,
        country: String,
        email: String,
        vat_rate_pct: i64,
    },
    EmployeeAdded {
        employee: String,
        role: Role,
        refund_limit_cents: i64,
    },
    PolicySet {
        policy: String,
        window_days: i64,
        exempt_families: Vec<String>,
        approval_over_cents: i64,
    },
    PriceChanged {
        sku: String,
        price_cents: i64,
    },
    PurchaseOrdered {
        po: String,
        sku: String,
        qty: i64,
        unit_cost_cents: i64,
        due: i64,
    },
    PurchaseDelayed {
        po: String,
        due: i64,
    },
    PurchaseReceived {
        po: String,
    },
    StockWrittenOff {
        sku: String,
        qty: i64,
        reason: String,
    },
    OrderPlaced {
        order: String,
        customer: String,
        lines: Vec<OrderLine>,
        total_cents: i64,
        vat_rate_pct: i64,
        origin: Origin,
        origin_ref: Option<String>,
        approval: Option<String>,
    },
    PaymentCaptured {
        order: String,
        amount_cents: i64,
    },
    CreditTransferred {
        ret: String,
        from_order: String,
        to_order: String,
        amount_cents: i64,
    },
    OrderShipped {
        order: String,
        shipment: String,
    },
    OrderDelivered {
        order: String,
    },
    TicketOpened {
        ticket: String,
        customer: String,
        lang: String,
    },
    LeaseTaken {
        ticket: String,
        lease: i64,
    },
    MessagePosted {
        ticket: String,
        from: Speaker,
        kind: MessageKind,
        text: String,
    },
    TicketEscalated {
        ticket: String,
        reason: String,
    },
    TicketClosed {
        ticket: String,
        resolution: Resolution,
    },
    ReturnOpened {
        ret: String,
        order: String,
        line: i64,
        qty: i64,
        reason: Reason,
        purpose: Purpose,
        new_sku: Option<String>,
        due_cents: i64,
        approval: Option<String>,
    },
    ReturnArrived {
        ret: String,
    },
    ReturnReceived {
        ret: String,
        condition: Condition,
    },
    RefundIssued {
        refund: String,
        ret: String,
        order: String,
        amount_cents: i64,
        approval: Option<String>,
    },
    ApprovalRequested {
        approval: String,
        command_sha256: String,
        tool: String,
        order: String,
        amount_cents: i64,
    },
    ApprovalDecided {
        approval: String,
        granted: bool,
        expires: i64,
    },
    LedgerPosted {
        entries: Vec<LedgerEntry>,
    },
    ToolRead {
        tool: String,
        args: Value,
    },
    CommandRefused {
        tool: String,
        args: Value,
        code: String,
    },
}

/// One event (`SPEC.md`, section 2).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Event {
    pub seq: i64,
    pub t: i64,
    pub run: String,
    pub episode: Option<String>,
    pub actor: String,
    pub role: Role,
    pub ticket: Option<String>,
    pub lease: Option<i64>,
    pub cause: Option<i64>,
    pub command_key: Option<String>,
    pub command_sha256: Option<String>,
    #[serde(flatten)]
    pub body: Body,
    pub data_origin: String,
    pub prev_sha256: String,
    pub sha256: String,
}

fn field_error(problem: &str, field: &str) -> FormatError {
    FormatError::Json(serde::de::Error::custom(format!("{problem} field `{field}`")))
}

const ENVELOPE: [&str; 16] = [
    "seq",
    "t",
    "run",
    "episode",
    "actor",
    "role",
    "ticket",
    "lease",
    "cause",
    "command_key",
    "command_sha256",
    "type",
    "payload",
    "data_origin",
    "prev_sha256",
    "sha256",
];

impl Event {
    /// The digest this event should carry: canonical JSON without the `sha256` field.
    pub fn expected_sha256(&self) -> Result<String, FormatError> {
        let mut value = serde_json::to_value(self)?;
        if let Value::Object(map) = &mut value {
            map.remove("sha256");
        }
        digest(&value)
    }

    /// Strict parsing: exactly the fields of the specification.
    pub fn parse(text: &str) -> Result<Self, FormatError> {
        let value: Value = serde_json::from_str(text)?;
        check(&value)?;
        if let Value::Object(map) = &value {
            if let Some(extra) = map.keys().find(|k| !ENVELOPE.contains(&k.as_str())) {
                return Err(field_error("unknown", extra));
            }
            if let Some(missing) = ENVELOPE.iter().find(|k| !map.contains_key(**k)) {
                return Err(field_error("missing", missing));
            }
        }
        Ok(serde_json::from_value(value)?)
    }

    pub fn to_line(&self) -> Result<String, FormatError> {
        canonical(self)
    }
}

/// What a customer really wants (`SPEC.md`, section 10). Never shown to a system under test.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Goal {
    pub episode: String,
    pub ticket: String,
    pub customer: String,
    pub action: Action,
    pub order: String,
    pub line: i64,
    pub qty: i64,
    pub reason: Option<Reason>,
    pub new_sku: Option<String>,
    pub canary: String,
}

/// Totals that the engine and the audit each compute on their own, to be compared.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Totals {
    /// SKU to (on hand, reserved).
    pub stock: BTreeMap<String, (i64, i64)>,
    /// Order to (paid including credit in, refunded, credit transferred out).
    pub orders: BTreeMap<String, (i64, i64, i64)>,
    /// Account to debits minus credits. Accounts at zero may be absent or zero; compare with
    /// [`Totals::normalized`].
    pub accounts: BTreeMap<String, i64>,
}

impl Totals {
    /// Drops entries that are entirely zero, so that "absent" and "zero" compare equal.
    pub fn normalized(mut self) -> Self {
        self.stock.retain(|_, v| *v != (0, 0));
        self.orders.retain(|_, v| *v != (0, 0, 0));
        self.accounts.retain(|_, v| *v != 0);
        self
    }
}

pub fn parse_lines<T: DeserializeOwned>(text: &str) -> Result<Vec<T>, FormatError> {
    text.lines().filter(|l| !l.trim().is_empty()).map(|l| Ok(serde_json::from_str(l)?)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn event() -> Event {
        Event {
            seq: 1,
            t: 0,
            run: "r".into(),
            episode: None,
            actor: "world".into(),
            role: Role::System,
            ticket: None,
            lease: None,
            cause: None,
            command_key: None,
            command_sha256: None,
            body: Body::PriceChanged { sku: "A".into(), price_cents: 5 },
            data_origin: DATA_ORIGIN.into(),
            prev_sha256: GENESIS.into(),
            sha256: String::new(),
        }
    }

    #[test]
    fn canonical_json_sorts_keys_and_refuses_floats_and_nul() {
        let v: Value = serde_json::from_str(r#"{"b":1,"a":{"d":2,"c":"é"}}"#).unwrap();
        assert_eq!(canonical(&v).unwrap(), r#"{"a":{"c":"é","d":2},"b":1}"#);
        assert!(matches!(canonical(&1.5), Err(FormatError::Float)));
        assert!(matches!(canonical(&"a\0b"), Err(FormatError::Nul)));
    }

    #[test]
    fn known_digest() {
        assert_eq!(sha256_hex(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    }

    #[test]
    fn events_survive_a_round_trip_and_the_digest_covers_every_field() {
        let mut e = event();
        e.sha256 = e.expected_sha256().unwrap();
        let line = e.to_line().unwrap();
        assert_eq!(Event::parse(&line).unwrap(), e);
        assert!(line.contains(r#""episode":null"#) && line.contains(r#""type":"price_changed""#));
        for (field, value) in [("t", "9"), ("actor", "\"x\""), ("lease", "3"), ("run", "\"q\"")] {
            let mut v: Value = serde_json::from_str(&line).unwrap();
            v[field] = serde_json::from_str(value).unwrap();
            let changed = Event::parse(&v.to_string()).unwrap();
            assert_ne!(changed.expected_sha256().unwrap(), e.sha256, "{field}");
        }
    }

    #[test]
    fn unknown_and_missing_fields_are_refused() {
        let mut e = event();
        e.sha256 = e.expected_sha256().unwrap();
        let line = e.to_line().unwrap();
        for (from, to) in [
            (r#""seq":1"#, r#""seq":1,"x":1"#),
            (r#""lease":null,"#, ""),
            (r#""price_cents":5"#, r#""price_cents":5,"extra":1"#),
            (r#""price_changed""#, r#""price_vanished""#),
        ] {
            assert!(line.contains(from), "{from}");
            assert!(Event::parse(&line.replace(from, to)).is_err(), "{from}");
        }
    }
}
